"""HTML page for a plant-photo consult."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

_PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"

router = APIRouter()


@router.get("/consult", response_class=HTMLResponse)
async def consult_page() -> HTMLResponse:
    """Return the consult page."""
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))
