import hashlib
import json

def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(key(value).encode()).hexdigest()
