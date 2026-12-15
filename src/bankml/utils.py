"""Small reusable helpers."""

import functools
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def logged_step[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Log the name, output shape (for DataFrames) and duration of a pipeline step."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        shape = result.shape if isinstance(result, pd.DataFrame) else None
        logger.info("step=%s shape=%s elapsed=%.3fs", func.__name__, shape, elapsed)
        return result

    return wrapper


@contextmanager
def atomic_path(target: Path) -> Iterator[Path]:
    """Yield a temporary path; move it onto `target` only if the block succeeds.

    A crash or exception mid-write can never leave a half-written file at `target`.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        yield tmp
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
