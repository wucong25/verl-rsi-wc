"""Report from controller ledger only. No plugin imports or GPU access."""


def render(ledger):
    lines = ["# RSI run report", "", f"Status: {ledger['stop']}",
             f"Charged baseline + trials: {ledger['seconds']:.3f} seconds",
             "", "Single-account integrity checks; no clean holdout release or superiority claim."]
    if "evolution" in ledger and ledger["evolution"]["target_rate"] is not None:
        progress = ledger["evolution"]
        confirmed = progress["confirmed"]
        lines += ["", f"Throughput target: {progress['target_rate']:.3f}",
                  f"Required fresh confirmations: {progress['required_confirmations']}",
                  f"Best eligible measurement: {progress['best_rate']:.3f}"]
        if confirmed:
            lines.append(f"Confirmed median throughput: {confirmed['median_rate']:.3f}")
    lines += ["", "| Turn | Status | Throughput | Adopted | Reason |",
             "|---|---|---:|---|---|"]
    for row in ledger["turns"]:
        lines.append(f"| {row['turn']} | {row['status']} | {row.get('throughput') or '—'} | "
                     f"{row['decision']['adopt']} | {row['decision']['reason']} |")
    return "\n".join(lines) + "\n"
