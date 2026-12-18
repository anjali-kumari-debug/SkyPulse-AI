"""FastAPI application. A thin control surface: the agent itself will not run through HTTP."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response, status

from skypulse import __version__
from skypulse.config import Settings
from skypulse.models import Model, ProviderHealth
from skypulse.providers.registry import Providers, create_providers

logger = logging.getLogger(__name__)


class HealthReport(Model):
    status: Literal["ok", "degraded"]
    version: str
    mode: Literal["sequential", "concurrent"]
    providers: dict[str, ProviderHealth]


def create_app(settings: Settings | None = None, providers: Providers | None = None) -> FastAPI:
    """Build the app. Tests can pass their own settings or providers."""
    config = settings or Settings()
    active = providers or create_providers(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await active.start()
        names = {role: provider.name for role, provider in active.items()}
        logger.info("started", extra={"mode": config.mode, "providers": names})
        try:
            yield
        finally:
            await active.close()
            logger.info("stopped")

    app = FastAPI(title="SkyPulse AI", version=__version__, lifespan=lifespan)

    @app.get("/health", responses={503: {"model": HealthReport}})
    async def health(response: Response) -> HealthReport:
        report = await active.health()
        healthy = all(p.healthy for p in report.values())
        if not healthy:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthReport(
            status="ok" if healthy else "degraded",
            version=__version__,
            mode=config.mode,
            providers=report,
        )

    return app
