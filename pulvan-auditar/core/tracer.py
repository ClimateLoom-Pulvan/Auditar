"""Execution tracer decorator for Pulvan Auditar."""

import functools
import time
from typing import Any, Callable, Dict, List, TypeVar

T = TypeVar("T")


class TraceRecord:
    """A single traced function invocation."""

    def __init__(self, name: str, elapsed: float, args: tuple, kwargs: Dict[str, Any], result: Any) -> None:
        self.name = name
        self.elapsed = elapsed
        self.args = args
        self.kwargs = kwargs
        self.result = result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "elapsed_seconds": self.elapsed,
            "args": self.args,
            "kwargs": self.kwargs,
            "result": repr(self.result),
        }


class Tracer:
    """Decorator-based tracer that records function inputs and execution time."""

    def __init__(self) -> None:
        self.records: List[TraceRecord] = []

    def trace(self, func: Callable[..., T]) -> Callable[..., T]:
        """Wrap a function to store trace metadata after each call."""

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            record = TraceRecord(func.__name__, elapsed, args, kwargs, result)
            self.records.append(record)
            return result

        return wrapper

    def get_records(self) -> List[Dict[str, Any]]:
        """Return recorded trace metadata in dictionary form."""
        return [record.to_dict() for record in self.records]
