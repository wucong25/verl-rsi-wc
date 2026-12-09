"""Editable reference stage for the isolated pipeline-candidate runner."""

import json
import math
import sys


def clipped_loss(rows, clip):
    total = 0.0
    active = 0
    for logp, old, advantage, mask in rows:
        if mask:
            ratio = math.exp(min(20.0, max(-20.0, logp - old)))
            clipped = min(1.0 + clip, max(1.0 - clip, ratio))
            total += max(-advantage * ratio, -advantage * clipped)
            active += 1
    return total / active


if __name__ == "__main__":
    batch = json.load(sys.stdin)
    print(json.dumps([clipped_loss(case["rows"], case["clip"]) for case in batch]))
