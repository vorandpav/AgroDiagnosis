"""The API lifespan builds the guide index."""

from httpx import AsyncClient

from src.app import app
from src.services.guides import GuideIndex


async def test_lifespan_loads_guide_index(client: AsyncClient) -> None:
    """Startup leaves a searchable index on app state."""
    del client
    index = app.state.guide_index
    assert isinstance(index, GuideIndex)
    assert isinstance(index.search("leaf mold", k=2), list)
