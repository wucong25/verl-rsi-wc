"""Cross-stage ports. No hardware, training framework or concrete plugin imports."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


CONFIRM = "evolution_goal_confirmation"
MEMORY_PROBE = "evolution_memory_probe"
GAIN_AUDIT = "evolution_gain_audit"
BENCHMARK_ARMS = ("random", "physics", "feedback", "tpe", "adaptive")


@dataclass(frozen=True)
class Budget:
    trials: int
    timeout: float
    total_seconds: float


@dataclass(frozen=True)
class EvolutionGoal:
    target_rate: float | None = None
    target_gain: float | None = None
    confirmations: int = 2
    plateau_rounds: int = 3
    memory_probes: int = 0
    gain_audits: int = 0
    bottleneck_search: bool = False
    benchmark_arm: str | None = None
    bayesian_search: bool = False


@dataclass(frozen=True)
class RunSpec:
    output: Path
    context: dict
    identity: str
    seed: int
    budget: Budget
    min_gain: float = .03
    stop_above_rate: float | None = None
    boundary: bool = False
    require_reward: bool = True
    evolve_neighbors: bool = False
    max_peak_gib: float | None = None
    gain_audit: bool = False
    random_control: bool = False
    evolution: EvolutionGoal | None = None


@dataclass(frozen=True)
class Evaluation:
    passed: bool
    checks: tuple


@dataclass(frozen=True)
class Decision:
    adopt: bool
    reason: str
    gain: float | None = None
    release: bool = False


class Target(Protocol):
    """The controller receives a constructed target, never a stack name."""
    base: dict
    space: list

    def prepare(self, context: dict) -> None: ...
    def snapshot(self) -> dict: ...
    def execute(self, directory: Path, config: dict, timeout: float) -> dict: ...


class Evaluator(Protocol):
    def evaluate(self, result: dict, baseline: dict) -> Evaluation: ...


class Goal(Protocol):
    def decide(self, evaluation: Evaluation, result: dict, parent: dict) -> Decision: ...
