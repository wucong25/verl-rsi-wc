"""Compatibility for the Ascend image's namespace-only NVRX installation."""

from importlib.metadata import PackageNotFoundError, version
import os

if os.environ.get("RSI_STAGE_EVENTS"):
    from rsi.runtime.stage_telemetry import install as install_stage_telemetry
    install_stage_telemetry()

if os.environ.get("VERL_RSI_PLACEMENT"):
    from rsi.affinity import install

    install()

try:
    import nvidia_resiliency_ext
except ImportError:
    pass
else:
    if not hasattr(nvidia_resiliency_ext, "__version__"):
        try:
            nvidia_resiliency_ext.__version__ = version("nvidia-resiliency-ext")
        except PackageNotFoundError:
            pass
