"""Report from controller ledger only. No plugin imports or GPU access."""


def render(ledger):
    lines = ["# RSI run report", "", f"Status: {ledger['stop']}",
             f"Charged baseline + trials: {ledger['seconds']:.3f} seconds",
             "", "Single-account integrity checks; no clean holdout release or superiority claim.",
             "", "| Turn | Status | Throughput | Adopted | Reason |",
             "|---|---|---:|---|---|"]
    for row in ledger["turns"]:
        lines.append(f"| {row['turn']} | {row['status']} | {row.get('throughput') or '—'} | "
                     f"{row['decision']['adopt']} | {row['decision']['reason']} |")
    return "\n".join(lines) + "\n"
