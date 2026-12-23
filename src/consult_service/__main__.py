"""Runs the consult service."""

from __future__ import annotations

import uvicorn

from src import config, logging_config, telemetry


def main() -> None:
    """Run the consult HTTP service with settings loaded from the environment."""
    settings = config.get_settings()
    logging_config.setup_logging(settings.log_level)
    telemetry.setup_telemetry(settings.inference_min_seconds)
    uvicorn.run(
        "src.consult_service.app:app",
        host=settings.consult_host,
        port=settings.consult_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
