from __future__ import annotations

import os
from pathlib import Path


def configure_jax_runtime() -> None:
    project_root = Path(__file__).resolve().parents[2]
    cache_dir = project_root / "artifacts" / "jax_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
