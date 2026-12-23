"""The consult page is served and names the consult response fields."""

from pathlib import Path

from httpx import AsyncClient

_WEB = Path(__file__).parents[1] / "src" / "web"
_IDS = (
    "consult-form",
    "consult-file",
    "consult-note",
    "consult-submit",
    "consult-error",
    "consult-result",
    "consult-image",
    "consult-message",
    "consult-leaves",
    "consult-queries",
    "consult-citations",
)


async def test_consult_page_contains_the_form(client: AsyncClient) -> None:
    """GET /consult returns the upload form."""
    response = await client.get("/consult")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for element_id in _IDS:
        assert f'id="{element_id}"' in response.text


def test_page_script_reads_consult_fields() -> None:
    """The renderer names the JSON fields the schema sends."""
    script = (_WEB / "consult.js").read_text(encoding="utf-8")
    for field in (
        "annotated_image_base64",
        "leaves",
        "queries",
        "citations",
        "message",
        "status",
        "advice",
        "model_version",
    ):
        assert field in script
    assert "/api/v1/consult" in script
    assert 'formData.append("file"' in script
    assert 'formData.append("note"' in script
