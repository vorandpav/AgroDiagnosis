"""Chat-completions adapter for the course LLM gateway."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """One tool call returned by the gateway."""

    call_id: str
    name: str
    arguments: str


class ChatTurn(BaseModel):
    """Assistant turn, either text or tool calls."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ChatCompleter(Protocol):
    """Send one chat request."""

    def complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> ChatTurn:
        """Return the assistant turn."""


class _Function(Protocol):
    name: str
    arguments: str


class _ToolCallView(Protocol):
    id: str
    function: _Function


class _MessageView(Protocol):
    content: object
    tool_calls: list[_ToolCallView] | None


class _ChoiceView(Protocol):
    message: _MessageView


class _ResponseView(Protocol):
    choices: list[_ChoiceView]


class _Completions(Protocol):
    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> _ResponseView:
        """Create a chat completion."""


class _Chat(Protocol):
    completions: _Completions


class _GatewayClient(Protocol):
    chat: _Chat


class OpenAIChatCompleter:
    """Call an OpenAI-compatible client without enabling reasoning."""

    def __init__(self, client: _GatewayClient, model: str) -> None:
        self._client = client
        self._model = model

    def complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> ChatTurn:
        """Return the first choice as a chat turn."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=tools,
        )
        message = response.choices[0].message
        calls = [
            ToolCall(
                call_id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for call in (message.tool_calls or [])
        ]
        content = message.content if isinstance(message.content, str) else None
        return ChatTurn(content=content, tool_calls=calls)
