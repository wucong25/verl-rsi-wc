"""Compatibility entry point; implementation: rsi.runtime.policy."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("rsi.runtime.policy", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("rsi.runtime.policy")
