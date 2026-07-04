"""Centralized tracing: noop when LANGSMITH_API_KEY is not set."""

import os
from functools import wraps

TRACING_ENABLED = bool(os.environ.get("LANGSMITH_API_KEY"))

if TRACING_ENABLED:
    from langsmith import traceable as _traceable

    def traceable(*args, **kwargs):
        return _traceable(*args, **kwargs)

else:
    def traceable(*dec_args, **dec_kwargs):
        def decorator(f):
            @wraps(f)
            def wrapper(*args, **kwargs):
                return f(*args, **kwargs)
            return wrapper
        return decorator
