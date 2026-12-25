"""Domain-grouped FastAPI routers for the RetroSchem HTTP API.

Algorithm stage: Web API Layer / Storefront & Workbench (router package exports).
"""

from .storefront import router as storefront_router
from .training import router as training_router
from .workbench import router as workbench_router

__all__ = [
    "storefront_router",
    "training_router",
    "workbench_router",
]
