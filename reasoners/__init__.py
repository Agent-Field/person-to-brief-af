__all__ = ["entry_router", "identity_router", "synthesis_router", "themes_router"]


def __getattr__(name: str):
    """Load AgentField routers lazily so deterministic helpers can be tested alone."""
    if name == "entry_router":
        from .entry import router
        return router
    if name == "identity_router":
        from .identity import router
        return router
    if name == "synthesis_router":
        from .synthesis import router
        return router
    if name == "themes_router":
        from .themes import router
        return router
    raise AttributeError(name)
