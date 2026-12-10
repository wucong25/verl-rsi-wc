"""Compatibility entry point; implementation: rsi.plugins.workflows.high_order_benchmark."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("rsi.plugins.workflows.high_order_benchmark", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("rsi.plugins.workflows.high_order_benchmark")
