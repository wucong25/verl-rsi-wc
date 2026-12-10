"""Candidate execution boundary; lazily loaded CPU qualification API."""


def __getattr__(name):
    if name in {"evaluate", "fixtures", "run"}:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)
