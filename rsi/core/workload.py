"""Extract comparable prompt-batch receipts from scored observations."""


def prompt_receipt(result):
    rows = {step: {event["sha256"] for event in result.get("prompt_batches", []) if event["step"] == step}
            for step in (2, 3)}
    if all(len(hashes) == 1 for hashes in rows.values()):
        return [next(iter(hashes)) for hashes in rows.values()]
    return None
