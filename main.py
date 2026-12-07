"""Vercel entrypoint for RadiologyAssistant.

Vercel loads the ``app`` object from this root-level module. The actual
FastAPI application lives in ``api/search.py``.
"""

from api.search import app

__all__ = ["app"]
