"""Latency / throughput measurements (wall-clock, therefore kept out of the deterministic metrics)."""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import scipy
import sklearn

from .model import IlliquidPricer
from .schema import Table


def environment() -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "threads_used": 1,
    }


def latency_benchmark(pricer: IlliquidPricer, table: Table, n_single: int = 300, batch: int = 3000) -> dict:
    t_single = []
    for i in range(n_single):
        row = table.take([i % len(table)])
        t0 = time.perf_counter()
        pricer.predict_interval(row, alpha=0.1, method="mondrian")
        t_single.append((time.perf_counter() - t0) * 1e3)
    t_single = np.asarray(t_single[10:])                     # drop warm-up
    big = table.take(np.arange(batch) % len(table))
    t0 = time.perf_counter()
    pricer.predict_interval(big, alpha=0.1, method="mondrian")
    dt = time.perf_counter() - t0
    return {
        "single_bond_ms": {"p50": float(np.percentile(t_single, 50)), "p95": float(np.percentile(t_single, 95)),
                           "p99": float(np.percentile(t_single, 99))},
        "batch": {"size": batch, "seconds": dt, "bonds_per_second": batch / dt},
    }
