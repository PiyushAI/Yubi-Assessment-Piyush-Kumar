"""Ablation: does anchoring the ML model to the risk-free PV (domain structure) help?

Compares point-estimate MAE (price points per 100 face) of
  (a) benchmark only  : risk-free PV, no learning
  (b) unanchored GBM  : same features, target = price directly
  (c) anchored GBM    : target = price - benchmark   (the shipped model)
on an in-distribution test set and on a *rate-regime* test set whose curves sit +3pp
above anything seen in training (everything else in the data-generating process is unchanged).
"""
from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from .data import World, generate_market
from .model import IlliquidPricer, _features, _hgb
from .schema import LABEL, validate_features


def run_ablation(seed: int = 7, n_train: int = 6000, n_test: int = 3000, rate_shift: float = 0.03) -> dict:
    world = World.make(seed)
    rng = np.random.default_rng(seed + 1)
    train = generate_market(n_train, rng, world)
    test_in = generate_market(n_test, rng, world)
    shifted_world = World(curves=world.curves + np.array([rate_shift, 0.0, 0.0]))
    test_rates = generate_market(n_test, rng, shifted_world)

    Xtr, btr = _features(validate_features(train.drop(LABEL)))
    with threadpool_limits(limits=1):
        unanchored = _hgb(seed).fit(Xtr, train[LABEL])
    anchored = IlliquidPricer(seed=seed).fit(train)

    out = {}
    for name, tbl in (("in_distribution", test_in), ("rate_regime_plus_3pp", test_rates)):
        X, b = _features(validate_features(tbl.drop(LABEL)))
        y = tbl[LABEL]
        with threadpool_limits(limits=1):
            p_un = unanchored.predict(X)
        p_an, _, _ = anchored.point_and_sigma(tbl)
        out[name] = {
            "mae_benchmark_only": float(np.mean(np.abs(y - b))),
            "mae_unanchored_gbm": float(np.mean(np.abs(y - p_un))),
            "mae_anchored_gbm": float(np.mean(np.abs(y - p_an))),
        }
    return out
