"""Frozen Qwen/verl bridge implementing the target port (single account)."""
import hashlib
from rsi.sandbox import process as subprocess
import time

from rsi.sandbox.locks import device_lease


class FrozenVerlTarget:
    minimum_seconds = 120

    def __init__(self, stage, context, space, adapter, verify, validate, enrich, allowed, telemetry="light"):
        self.stage, self.context, self.space = stage, context, space
        self.adapter, self.base = adapter, adapter.BASE
        self.verify, self.validate, self.enrich, self.allowed = verify, validate, enrich, allowed
        self.seal = None
        self.telemetry = telemetry

    def prepare(self, context):
        if context["hardware"]["cards"] != 16:
            raise ValueError("Frozen Qwen target requires exactly 16 devices")
        self.verify(self.stage, context)
        for config in self.space:
            if set(config) - self.allowed:
                raise ValueError("Live search contains unmodeled or semantic overrides")
        self.seal = self.adapter.code_snapshot(self.stage)

    def snapshot(self):
        return {"target": "frozen-qwen35-geo3k-v1", "code": self.adapter.code_snapshot(self.stage),
                "telemetry": self.telemetry,
                "launcher": hashlib.sha256((self.stage / "run-arm.sh").read_bytes()).hexdigest()}

    def execute(self, directory, config, timeout):
        started = time.monotonic()
        with device_lease("ascend", range(16)):
            try:
                result = self.adapter.execute(self.stage, str(directory.relative_to(self.stage)), config,
                    timeout, self.seal, allowed_fields=self.allowed, telemetry=self.telemetry,
                    configuration_validator=lambda resolved: self.validate(self.context, config, resolved))
                return self.enrich(result, directory)
            except (ValueError, subprocess.SubprocessError) as error:
                return {"status": "invalid_config", "error": str(error),
                        "elapsed_seconds": time.monotonic() - started}
