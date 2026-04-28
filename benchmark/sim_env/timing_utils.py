"""Dummy timing utils module for compatibility."""

ENABLE_DETAILED_TIMING = False

from contextlib import contextmanager
from functools import wraps

@contextmanager
def Timer(name: str):
    """Dummy timer context manager."""
    yield

def timed(arg=None):
    """Dummy timing decorator that supports both @timed and @timed("name")."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper

    if arg is None:
        # @timed (no parentheses)
        return decorator
    elif callable(arg):
        # @timed (no parentheses but function passed directly)
        return decorator(arg)
    else:
        # @timed("name") (string argument)
        def inner_decorator(func):
            return decorator(func)
        return inner_decorator
