"""
Utility Functions
=================

General-purpose helpers used across the Computational Ethology project.
These cover logging, reproducibility, file I/O, timing, and path management.

Why a dedicated utils module?
    Centralising cross-cutting concerns avoids code duplication and ensures
    every notebook/script uses the *same* logging format, the *same* random
    seed strategy, etc.

Typical usage::

    from src.utils import setup_logging, set_random_seed, get_project_root

    logger = setup_logging()
    set_random_seed(42)
    root   = get_project_root()
"""

from __future__ import annotations

import functools
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# Module-level logger (used internally; callers should use setup_logging)
# ---------------------------------------------------------------------------
_module_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════
def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return a project-wide logger.

    Sets up a ``StreamHandler`` with a human-readable format that includes
    the timestamp, log level, and message.  Calling this function multiple
    times is safe – it will not add duplicate handlers.

    Args:
        level: Logging level as a string.  Common values are
            ``'DEBUG'``, ``'INFO'``, ``'WARNING'``, ``'ERROR'``.

    Returns:
        A configured ``logging.Logger`` instance named
        ``'computational_ethology'``.

    Example::

        logger = setup_logging('DEBUG')
        logger.info('Pipeline started')
    """
    logger = logging.getLogger("computational_ethology")

    # Avoid adding handlers more than once (e.g. when Jupyter re-runs a cell)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


# ═══════════════════════════════════════════════════════════════════════════
# Reproducibility
# ═══════════════════════════════════════════════════════════════════════════
def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across libraries.

    Ensuring deterministic results is **critical** in scientific computing.
    This function seeds Python's built-in ``random``, NumPy, and (if
    available) sets the ``PYTHONHASHSEED`` environment variable.

    Args:
        seed: Integer seed value.  The default ``42`` is a common convention.

    Example::

        set_random_seed(42)
        # All subsequent random operations will be reproducible
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    _module_logger.debug("Random seed set to %d", seed)


# ═══════════════════════════════════════════════════════════════════════════
# File-system helpers
# ═══════════════════════════════════════════════════════════════════════════
def ensure_directory(path: Union[str, Path]) -> Path:
    """Create a directory (and parents) if it does not already exist.

    This is a thin wrapper around ``Path.mkdir(parents=True, exist_ok=True)``
    with added logging.

    Args:
        path: Directory path to create.

    Returns:
        The resolved ``Path`` object.

    Example::

        output_dir = ensure_directory('outputs/figures')
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    _module_logger.debug("Directory ensured: %s", p)
    return p


def get_project_root() -> Path:
    """Find and return the project root directory.

    The heuristic walks upward from *this file* until it finds a directory
    containing ``setup.py`` or ``requirements.txt``, which signals the
    project root.  If neither is found, falls back to the parent of ``src/``.

    Returns:
        Absolute ``Path`` to the project root.

    Example::

        root = get_project_root()
        data_dir = root / 'data' / 'sample'
    """
    current = Path(__file__).resolve().parent  # src/
    # Walk up at most 5 levels (safety bound)
    for _ in range(5):
        if (current / "setup.py").exists() or (current / "requirements.txt").exists():
            return current
        current = current.parent
    # Fallback: assume src/ is one level below root
    return Path(__file__).resolve().parent.parent


# ═══════════════════════════════════════════════════════════════════════════
# DataFrame I/O
# ═══════════════════════════════════════════════════════════════════════════
def save_dataframe(
    df: "pd.DataFrame",
    path: Union[str, Path],
    format: str = "csv",
) -> None:
    """Save a pandas DataFrame to disk.

    Args:
        df: The DataFrame to save.
        path: Destination file path.
        format: File format – ``'csv'`` (default), ``'parquet'``, or
            ``'json'``.

    Raises:
        ValueError: If an unsupported format is specified.

    Example::

        save_dataframe(df, 'outputs/results.csv')
    """
    import pandas as pd  # local import keeps module lightweight

    path = Path(path)
    ensure_directory(path.parent)

    format_lower = format.lower()
    if format_lower == "csv":
        df.to_csv(path, index=False)
    elif format_lower == "parquet":
        df.to_parquet(path, index=False)
    elif format_lower == "json":
        df.to_json(path, orient="records", indent=2)
    else:
        raise ValueError(
            f"Unsupported format '{format}'. Choose from 'csv', 'parquet', 'json'."
        )

    _module_logger.info("DataFrame saved → %s (%s)", path, format_lower)


# ═══════════════════════════════════════════════════════════════════════════
# Configuration loading
# ═══════════════════════════════════════════════════════════════════════════
def load_config(path: Union[str, Path]) -> dict:
    """Load a configuration file (JSON or YAML).

    YAML support is optional – if ``pyyaml`` is not installed, only JSON
    files are supported.  This keeps the hard dependency list small.

    Args:
        path: Path to the config file (``.json`` or ``.yaml`` / ``.yml``).

    Returns:
        A dictionary of configuration values.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not recognised.

    Example::

        config = load_config('config.json')
        n_clusters = config.get('n_clusters', 3)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # optional dependency
        except ImportError:
            raise ImportError(
                "PyYAML is required to load YAML configs. "
                "Install it with: pip install pyyaml"
            )
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    else:
        raise ValueError(
            f"Unsupported config format '{suffix}'. Use .json or .yaml/.yml."
        )


# ═══════════════════════════════════════════════════════════════════════════
# Timing decorator
# ═══════════════════════════════════════════════════════════════════════════
def timer_decorator(func: Callable) -> Callable:
    """Decorator that logs the execution time of a function.

    This is useful for profiling computationally expensive steps in the
    analysis pipeline (e.g., building large networks or running clustering).

    Args:
        func: The function to wrap.

    Returns:
        The wrapped function with timing output.

    Example::

        @timer_decorator
        def expensive_computation(data):
            ...
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        _module_logger.info(
            "%s completed in %.3f seconds", func.__name__, elapsed
        )
        return result
    return wrapper


# ═══════════════════════════════════════════════════════════════════════════
# Number formatting
# ═══════════════════════════════════════════════════════════════════════════
def format_number(n: Union[int, float]) -> str:
    """Format a number into a human-readable string.

    Large numbers are abbreviated with K (thousands), M (millions), etc.
    Small numbers are returned as-is.

    Args:
        n: The number to format.

    Returns:
        A compact string representation.

    Example::

        >>> format_number(1500)
        '1.5K'
        >>> format_number(2_300_000)
        '2.3M'
        >>> format_number(42)
        '42'
    """
    abs_n = abs(n)
    sign = "-" if n < 0 else ""
    if abs_n >= 1_000_000_000:
        return f"{sign}{abs_n / 1_000_000_000:.1f}B"
    elif abs_n >= 1_000_000:
        return f"{sign}{abs_n / 1_000_000:.1f}M"
    elif abs_n >= 1_000:
        return f"{sign}{abs_n / 1_000:.1f}K"
    elif isinstance(n, float):
        return f"{sign}{abs_n:.2f}"
    else:
        return f"{sign}{abs_n}"
