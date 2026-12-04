"""Consult agent: gate a photo, diagnose leaf crops, answer from guides."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path

import asyncpg
from faststream.rabbit import RabbitBroker
from openai import OpenAIError
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

from src.config import Settings
from src.consult_service.guides import GuideIndex
from src.consult_service.images import DrawnLeaf, draw_leaves
from src.consult_service.llm import ChatCompleter, ChatTurn
from src.consult_service.names import leaf_title
from src.consult_service.queue import diagnose_crops
from src.schemas import (
    AdviceStatus,
    ConsultResponse,
    ConsultStatus,
    GuideHit,
    LeafBox,
    LeafView,
)

log = logging.getLogger(__name__)

_MAX_TOOL_FAILURES = 2
_HIT_CHARS = 1200
_MAX_CITATIONS = 8
_PHASE1_SYSTEM = (
    "Ты пропускаешь фото в классификатор болезней листьев. Классификатор обучен на одном "
    "листе в кадре. Болезнь сам не ставишь.\n"
    "Либо вызови reject_upload, если это не лист и не растение нашего домена, либо "
    "submit_leaves с одной рамкой на каждый лист.\n"
    "Координаты нормализованные от 0 до 1, x_min y_min x_max y_max, начало в левом верхнем "
    "углу. Не больше 32 рамок."
)
_PHASE2_SYSTEM = (
    "Ты пишешь один законченный ответ садоводу по-русски: коротко, спокойно, на «вы». "
    "Это не чат. Пользователь не ответит и не пришлёт следующее сообщение. Не задавай "
    "вопросов и не предлагай продолжение вроде «хотите, расскажу». В этом же тексте либо "
    "сразу дай совет, либо сразу напиши, что именно прочитать.\n"
    "Диагноз уже посчитал классификатор, его метку не меняешь и не оспариваешь.\n"
    "Для листа с advice=cited найди меры в справочнике. Запрос — короткая английская фраза "
    "из культуры и болезни, например cherry powdery mildew. Не вставляй в запрос текст "
    "пользователя и не переводи его заметку целиком.\n"
    "Для листа с advice=withheld не ищи эту болезнь и не советуй лечение; скажи своими словами, "
    "что по снимку диагноз неуверенный.\n"
    "В тексте для человека не пиши advice, cited, withheld, confidence и сырые числа вроде "
    "0.99. Не копируй метку Plant/Condition и не начинай с неё. Назови культуру и болезнь "
    "обычными словами. Важную мысль можно выделить **так**. Два-три коротких абзаца. "
    "Не выдумывай препараты: в ответе только то, что вернул search_growing_guides.\n"
    "После ответа, с новой строки, напиши SOURCES: и ниже только те source_url, на которые "
    "ты реально опирался. Адрес копируй из результатов поиска. Не перечисляй куски, которые "
    "не использовал. Если совет не из справочника, оставь после SOURCES: пусто."
)
_PHASE1_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "reject_upload",
            "description": "Reject a photo that is outside the leaf domain.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_leaves",
            "description": "Submit one normalized box per leaf.",
            "parameters": {
                "type": "object",
                "properties": {
                    "leaves": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x_min": {"type": "number"},
                                "y_min": {"type": "number"},
                                "x_max": {"type": "number"},
                                "y_max": {"type": "number"},
                            },
                            "required": ["x_min", "y_min", "x_max", "y_max"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["leaves"],
                "additionalProperties": False,
            },
        },
    },
]
_SEARCH_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "search_growing_guides",
            "description": (
                "Search the English growing-guide index. "
                "query is a short crop and disease phrase, not the user's message."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]


class RejectArgs(BaseModel):
    """Arguments for reject_upload."""

    reason: str = Field(min_length=1, max_length=500)


class SubmitLeavesArgs(BaseModel):
    """Arguments for submit_leaves."""

    leaves: list[LeafBox] = Field(min_length=1)


class SearchArgs(BaseModel):
    """Arguments for search_growing_guides."""

    query: str = Field(min_length=1)


def _media_type(filename: str | None) -> str:
    """Return the image media type for a supported suffix."""
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    raise ValueError("Uploaded file must be .jpg, .jpeg, or .png")


def _open_image(image_bytes: bytes) -> Image.Image:
    """Open uploaded bytes as an image."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not an image") from exc
    return image


def _load_arguments(raw: str) -> tuple[dict[str, object] | None, str | None]:
    """Parse a tool argument object."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(payload, dict):
        return None, "invalid JSON"
    fields: dict[str, object] = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            return None, "invalid JSON"
        fields[key] = value
    return fields, None


def _validate_model[ModelT: BaseModel](
    model: type[ModelT],
    payload: dict[str, object],
) -> tuple[ModelT | None, str | None]:
    """Validate tool arguments into a model."""
    try:
        return model.model_validate(payload), None
    except ValidationError:
        return None, "invalid arguments"


def _assistant_message(turn: ChatTurn) -> dict[str, object]:
    """Build the assistant tool-call message sent back to the gateway."""
    tool_calls: list[dict[str, object]] = [
        {
            "id": call.call_id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        for call in turn.tool_calls
    ]
    return {"role": "assistant", "content": turn.content, "tool_calls": tool_calls}


def _tool_message(call_id: str, content: str) -> dict[str, object]:
    """Build one tool result message."""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _fail_tool(
    messages: list[dict[str, object]],
    turn: ChatTurn,
    failures: int,
    detail: str,
) -> int:
    """Record a bad tool call and stop after the second failure."""
    messages.append(_assistant_message(turn))
    for call in turn.tool_calls:
        messages.append(_tool_message(call.call_id, detail))
    updated = failures + 1
    if updated >= _MAX_TOOL_FAILURES:
        raise RuntimeError("LLM tool call failed")
    return updated


def _gate_photo(
    image_bytes: bytes,
    media_type: str,
    note: str,
    settings: Settings,
    chat: ChatCompleter,
) -> ConsultResponse | list[LeafBox]:
    """Ask the model to reject the photo or return leaf boxes."""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    messages: list[dict[str, object]] = [
        {"role": "system", "content": _PHASE1_SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": note},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                },
            ],
        },
    ]
    failures = 0
    while True:
        turn = chat.complete(messages, _PHASE1_TOOLS)
        if len(turn.tool_calls) == 0:
            text = (turn.content or "").strip()
            if text:
                return ConsultResponse(status=ConsultStatus.rejected, message=text)
            failures = _fail_tool(messages, turn, failures, "call reject_upload or submit_leaves")
            continue
        if len(turn.tool_calls) != 1:
            failures = _fail_tool(messages, turn, failures, "exactly one tool call")
            continue
        call = turn.tool_calls[0]
        payload, error = _load_arguments(call.arguments)
        if error is not None or payload is None:
            failures = _fail_tool(messages, turn, failures, error or "invalid JSON")
            continue
        if call.name == "reject_upload":
            args, error = _validate_model(RejectArgs, payload)
            if error is not None or args is None:
                failures = _fail_tool(messages, turn, failures, error or "invalid arguments")
                continue
            return ConsultResponse(status=ConsultStatus.rejected, message=args.reason)
        if call.name == "submit_leaves":
            args, error = _validate_model(SubmitLeavesArgs, payload)
            if error is not None or args is None:
                failures = _fail_tool(messages, turn, failures, error or "invalid arguments")
                continue
            if len(args.leaves) > settings.consult_max_leaves:
                limit = settings.consult_max_leaves
                failures = _fail_tool(messages, turn, failures, f"at most {limit} leaves")
                continue
            return args.leaves
        failures = _fail_tool(messages, turn, failures, "unknown tool")


def _remember_hit(
    citations: list[GuideHit],
    seen: set[tuple[str, str, str]],
    hit: GuideHit,
) -> None:
    """Keep the first unique hit until the citation cap."""
    key = (hit.source_url, hit.section.value, hit.text)
    if key in seen or len(citations) >= _MAX_CITATIONS:
        return
    seen.add(key)
    citations.append(hit)


def _has_cited_leaf(leaves: list[LeafView]) -> bool:
    """Return whether treatment text is allowed for any leaf."""
    return any(leaf.advice is AdviceStatus.cited for leaf in leaves)


def _english_label_query(label: str) -> str:
    """Build a short English search from the classifier label."""
    crop, separator, disease = label.partition("/")
    if separator:
        crop_words = crop.replace("_", " ").strip().lower()
        disease_words = disease.replace("_", " ").strip().lower()
        if disease_words.startswith(f"{crop_words} "):
            return disease_words
        return f"{crop_words} {disease_words}".strip()
    return label.replace("_", " ").strip().lower()


def _must_search_message(query: str) -> str:
    """Tell the model the answer is invalid until this search runs."""
    return (
        "Ответ без поиска недействителен. Вызови search_growing_guides один раз "
        "короткой английской фразой из культуры и болезни. Не копируй заметку пользователя. "
        f"Запрос: {query}"
    )


def _answer_and_sources(text: str, citations: list[GuideHit]) -> tuple[str, list[GuideHit]]:
    """Hide the SOURCES block and keep only the hits whose URL it lists."""
    message, marker, tail = text.rpartition("SOURCES:")
    if not marker:
        return text.strip(), []
    listed = {
        line.strip().lstrip("-•").strip().rstrip(".,);")
        for line in tail.splitlines()
        if line.strip().lstrip("-•").strip().startswith("http")
    }
    keys = {url.rstrip("/") for url in listed}
    used = [hit for hit in citations if hit.source_url.rstrip("/") in keys]
    return message.strip(), used


def _shown_hits(hits: list[GuideHit]) -> str:
    """Serialize hits for the model, with each passage cut short."""
    shown = [
        {
            "source_url": hit.source_url,
            "crop": hit.crop,
            "disease": hit.disease,
            "section": hit.section.value,
            "text": hit.text[:_HIT_CHARS],
            "score": hit.score,
        }
        for hit in hits
    ]
    return json.dumps(shown, ensure_ascii=False)


def _store_hits(
    query: str,
    settings: Settings,
    guides: GuideIndex,
    queries: list[str],
    citations: list[GuideHit],
    seen: set[tuple[str, str, str]],
) -> list[GuideHit]:
    """Run one guide search and keep its query and hits."""
    hits = guides.search(query, settings.consult_search_top_k)
    queries.append(query)
    for hit in hits:
        _remember_hit(citations, seen, hit)
    return hits


def _record_search_turn(
    turn: ChatTurn,
    messages: list[dict[str, object]],
    settings: Settings,
    guides: GuideIndex,
    queries: list[str],
    citations: list[GuideHit],
    seen: set[tuple[str, str, str]],
) -> bool:
    """Record one search_growing_guides call. Return whether it ran."""
    if len(turn.tool_calls) != 1 or turn.tool_calls[0].name != "search_growing_guides":
        return False
    if len(queries) >= settings.consult_max_searches:
        return False
    call = turn.tool_calls[0]
    payload, error = _load_arguments(call.arguments)
    if error is not None or payload is None:
        return False
    args, error = _validate_model(SearchArgs, payload)
    if error is not None or args is None:
        return False
    hits = _store_hits(args.query, settings, guides, queries, citations, seen)
    messages.append(_assistant_message(turn))
    messages.append(_tool_message(call.call_id, _shown_hits(hits)))
    return True


def _phase2_messages(note: str, leaves: list[LeafView]) -> list[dict[str, object]]:
    """Build the text-only explanation conversation."""
    rows = [
        {
            "index": leaf.index,
            "label": leaf.label,
            "confidence": leaf.confidence,
            "advice": leaf.advice.value,
            "model_version": leaf.model_version,
        }
        for leaf in leaves
    ]
    return [
        {"role": "system", "content": _PHASE2_SYSTEM},
        {
            "role": "user",
            "content": f"Заметка: {note}\nЛистья: {json.dumps(rows, ensure_ascii=False)}",
        },
    ]


def _search_until_text(
    messages: list[dict[str, object]],
    settings: Settings,
    guides: GuideIndex,
    chat: ChatCompleter,
    queries: list[str],
    citations: list[GuideHit],
    seen: set[tuple[str, str, str]],
) -> str:
    """Run search tool calls until the model writes the Russian answer."""
    failures = 0
    for _turn_index in range(settings.consult_max_searches + _MAX_TOOL_FAILURES + 1):
        turn = chat.complete(messages, _SEARCH_TOOLS)
        if len(turn.tool_calls) == 0:
            text = (turn.content or "").strip()
            if not text:
                raise RuntimeError("LLM explanation failed")
            return text
        if len(turn.tool_calls) != 1 or turn.tool_calls[0].name != "search_growing_guides":
            failures = _fail_tool(messages, turn, failures, "call search_growing_guides")
            continue
        call = turn.tool_calls[0]
        if len(queries) >= settings.consult_max_searches:
            messages.append(_assistant_message(turn))
            messages.append(_tool_message(call.call_id, "search limit reached; write the answer"))
            continue
        if _record_search_turn(turn, messages, settings, guides, queries, citations, seen):
            continue
        _payload, error = _load_arguments(call.arguments)
        failures = _fail_tool(messages, turn, failures, error or "invalid arguments")
    raise RuntimeError("LLM explanation failed")


def _require_cited_search(
    text: str,
    leaves: list[LeafView],
    messages: list[dict[str, object]],
    settings: Settings,
    guides: GuideIndex,
    chat: ChatCompleter,
    queries: list[str],
    citations: list[GuideHit],
    seen: set[tuple[str, str, str]],
) -> tuple[str, list[str], list[GuideHit]]:
    """Demand one search for a cited leaf, then search the label if needed."""
    label = next(leaf.label for leaf in leaves if leaf.advice is AdviceStatus.cited)
    query = _english_label_query(label)
    messages.append({"role": "assistant", "content": text})
    messages.append({"role": "user", "content": _must_search_message(query)})
    turn = chat.complete(messages, _SEARCH_TOOLS)
    if _record_search_turn(turn, messages, settings, guides, queries, citations, seen):
        answer = _search_until_text(messages, settings, guides, chat, queries, citations, seen)
        message, used = _answer_and_sources(answer, citations)
        return message, queries, used
    _store_hits(query, settings, guides, queries, citations, seen)
    return text, queries, []


def _explain(
    note: str,
    leaves: list[LeafView],
    settings: Settings,
    guides: GuideIndex,
    chat: ChatCompleter,
) -> tuple[str, list[str], list[GuideHit]]:
    """Search the guides and return the Russian answer."""
    messages = _phase2_messages(note, leaves)
    queries: list[str] = []
    citations: list[GuideHit] = []
    seen: set[tuple[str, str, str]] = set()
    text = _search_until_text(messages, settings, guides, chat, queries, citations, seen)
    if queries or not _has_cited_leaf(leaves):
        message, used = _answer_and_sources(text, citations)
        return message, queries, used
    return _require_cited_search(
        text,
        leaves,
        messages,
        settings,
        guides,
        chat,
        queries,
        citations,
        seen,
    )


def _annotated_png(image: Image.Image, leaves: list[LeafView]) -> str:
    """Draw original boxes and return raw PNG base64."""
    drawn = draw_leaves(
        image,
        [
            DrawnLeaf(
                box=leaf.bbox,
                caption=leaf_title(leaf.label),
                advice=leaf.advice,
            )
            for leaf in leaves
        ],
    )
    buffer = io.BytesIO()
    drawn.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


async def run_consult(
    image_bytes: bytes,
    filename: str | None,
    note: str,
    settings: Settings,
    broker: RabbitBroker,
    pool: asyncpg.Pool,
    guides: GuideIndex,
    chat: ChatCompleter,
) -> ConsultResponse:
    """Reject a non-leaf photo or diagnose each leaf and answer from the guides."""
    if not image_bytes:
        raise ValueError("Uploaded file is empty")
    media_type = _media_type(filename)
    image = _open_image(image_bytes).convert("RGB")
    gated = _gate_photo(image_bytes, media_type, note, settings, chat)
    if isinstance(gated, ConsultResponse):
        return gated
    leaves = await diagnose_crops(image, gated, settings, broker, pool)
    annotated = _annotated_png(image, leaves)
    try:
        message, queries, citations = _explain(note, leaves, settings, guides, chat)
    except (RuntimeError, OpenAIError):
        log.exception("LLM explanation failed")
        message = "Диагноз готов, справочник сейчас недоступен."
        queries = []
        citations = []
    return ConsultResponse(
        status=ConsultStatus.diagnosed,
        message=message,
        annotated_image_base64=annotated,
        leaves=leaves,
        queries=queries,
        citations=citations,
    )
