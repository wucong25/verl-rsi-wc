"""Compatibility entry point; implementation: rsi.analyze.physics."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("rsi.analyze.physics", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("rsi.analyze.physics")
