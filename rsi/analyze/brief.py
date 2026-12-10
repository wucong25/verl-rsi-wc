"""Task brief separates measurements, predictions, and adopted state."""
import json


def render(identity, parent, audit, remaining):
    return "\n".join([
        "# Optimization task", "", f"Measurement context: {identity}",
        f"Remaining execution budget: {remaining:.3f} seconds",
        "", "## Measured incumbent", "```json", json.dumps(parent, indent=2), "```",
        "", "## Search advice (predictions, not evidence)", "```json",
        json.dumps({k: v for k, v in audit.items() if k != "ranking"}, indent=2), "```",
        "", "Frozen workload and evaluator must remain unchanged. Failed attempts consume budget.",
        "Adoption is provisional; no automatic release without independent confirmation.", "",
    ])
