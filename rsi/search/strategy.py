"""Stage-local strategy protocol, usable by model-guided or scripted proposers."""
from typing import Protocol


class Strategy(Protocol):
    observed: list

    def propose(self, baseline: dict) -> tuple: ...
    def observe(self, config: dict, result: dict, forecast: dict | None = None) -> None: ...
