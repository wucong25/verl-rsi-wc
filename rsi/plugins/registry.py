"""Lazy command registry. Listing capabilities does not import torch or verl."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    module: str
    description: str
    orchestration: str


COMMANDS = {
    "benchmark": Command("rsi.cli.benchmark", "Aggregate sealed multi-seed strategy comparisons", "offline"),
    "efficiency": Command("rsi.cli.efficiency", "Verify campaign receipts and report search efficiency", "offline"),
    "enrich-history": Command("rsi.cli.enrich_history", "Recover scored phase evidence into warm-start history", "offline"),
    "paired-search": Command("rsi.cli.paired_search", "Run a sequential paired random/adaptive suite", "controller-v1"),
    "diagnose": Command("rsi.cli.diagnose", "Normalize observed metrics and diagnose performance bottlenecks", "offline"),
    "source-audit": Command("rsi.cli.source_audit", "Verify source bindings for a resolved configuration", "offline"),
    "event-graph": Command("rsi.cli.event_graph", "Simulate RL event dependencies and resource lifetimes", "offline"),
    "experience": Command("rsi.cli.experience", "Archive and retrieve scoped campaign evidence", "offline"),
    "code-review": Command("rsi.cli.code_review", "Verify code qualification and training evidence", "offline"),
    "recover": Command("rsi.cli.recover", "Prepare and run separately budgeted stage-memory measurements", "measurement-only"),
    "evolve": Command("rsi.cli.evolve", "Replay measured feedback and export an evolved model history", "offline"),
    "physics": Command("rsi.cli.physics", "Model-aware profile/plan/replay/campaign", "controller-v1"),
    "population": Command("rsi.plugins.workflows.population", "Parallel PBT exploit/explore", "dedicated"),
    "schedule": Command("rsi.plugins.workflows.schedule", "Measured schedule evolution", "dedicated"),
    "perf": Command("rsi.plugins.workflows.perf", "Training and serving performance tuning", "dedicated"),
    "kernel": Command("rsi.plugins.workflows.kernel", "Kernel equivalence and benchmark", "dedicated"),
    "dgm": Command("rsi.plugins.workflows.dgm", "Restricted CPU pipeline patch qualification", "dedicated"),
    "pipeline": Command("rsi.search.pipeline", "Pipeline schedule simulation", "offline"),
    "topology": Command("rsi.plugins.hardware.topology", "Hardware topology inventory", "probe"),
    "placement": Command("rsi.plugins.hardware.placement", "NUMA/rank placement", "probe"),
    "bandwidth": Command("rsi.plugins.hardware.bandwidth", "Scoped bandwidth measurement", "probe"),
    "probe": Command("rsi.plugins.hardware.probe", "GEMM and host transfer probes", "probe"),
    "high-order": Command("rsi.plugins.workflows.high_order_benchmark", "Frozen historical comparison protocol", "dedicated"),
}


def command(name):
    try:
        return COMMANDS[name]
    except KeyError:
        raise ValueError(f"Unknown command plugin: {name}") from None
