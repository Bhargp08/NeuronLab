"""Application entrypoint for the NeuronLab API."""

from fastapi import FastAPI

from neuronlab_api import __version__
from neuronlab_api.api import health


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(
        title="NeuronLab API",
        version=__version__,
        summary="Computational neuroscience models exposed over HTTP.",
    )
    app.include_router(health.router)
    return app


app = create_app()
