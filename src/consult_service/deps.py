"""Dependencies for resources created in the consult-service lifespan."""

from typing import Annotated

import asyncpg
from fastapi import Depends, Request
from faststream.rabbit import RabbitBroker

from src.config import Settings
from src.consult_service.guides import GuideIndex


def get_settings(request: Request) -> Settings:
    """Return settings stored on the consult app."""
    return request.app.state.settings


def get_db_pool(request: Request) -> asyncpg.Pool:
    """Return the task-results pool stored on the consult app."""
    return request.app.state.db_pool


def get_broker(request: Request) -> RabbitBroker:
    """Return the connected broker stored on the consult app."""
    return request.app.state.broker


def get_guide_index(request: Request) -> GuideIndex:
    """Return the TF-IDF index built when the consult process started."""
    return request.app.state.guide_index


SettingsDep = Annotated[Settings, Depends(get_settings)]
PoolDep = Annotated[asyncpg.Pool, Depends(get_db_pool)]
BrokerDep = Annotated[RabbitBroker, Depends(get_broker)]
GuideIndexDep = Annotated[GuideIndex, Depends(get_guide_index)]
