"""Compatibility for the Ascend image's namespace-only NVRX installation."""

from importlib.metadata import PackageNotFoundError, version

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
