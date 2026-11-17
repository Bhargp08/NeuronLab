"""Health and readiness endpoints."""

from fastapi import APIRouter

from neuronlab_api import __version__

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict[str, str]:
    """Report that the service is up."""
    return {"status": "ok", "version": __version__}
