"""Single process API used by adapters and workflows.

This boundary centralizes process creation, but does not confer isolation.
Only sandbox.pipeline applies the existing restricted CPU-container policy.
Training adapters retain their explicit environment, deadlines and cleanup.
"""
from subprocess import (  # noqa: F401
    CalledProcessError, CompletedProcess, DEVNULL, PIPE, STDOUT,
    Popen, SubprocessError, TimeoutExpired, check_output, run,
)
