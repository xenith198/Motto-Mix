"""Fit the small stereo voice detector offline on local, grouped excerpts.

Each NPZ holds features from foreground.observations and the per-hop power
of the estimated vocal (v). Supply one directory
per validation group, keeping all versions of a track in the same group.
Only foreground.py and the existing DSP stack are needed during playback.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.special import expit

from foreground import features


def examples(path):
    with np.load(path, allow_pickle=False) as data:
        x = features(data["features"])
        # A 4096-sample FFT is centered one 2048-sample hop from its start.
        indexes = np.arange(5, len(x) - 5, 11)
        power = uniform_filter1d(data["v"].astype(float), 11)
        return x[indexes], (power[indexes + 1] > 10 ** (-26 / 10)).astype(float)


def fit(x, y, penalty=70):
    """Return coefficients in the original units, followed by the intercept."""
    if not np.isfinite(x).all() or len(np.unique(y)) != 2:
        raise ValueError("Need finite features and both vocal and quiet examples")
    mean, scale = x.mean(0), x.std(0).clip(0.02)
    design = (x - mean) / scale

    def loss(params):
        weights = params[:-1]
        logits = design @ weights + params[-1]
        errors = expit(logits) - y
        value = np.logaddexp(0, logits).sum() - y @ logits + penalty * (weights @ weights) / 2
        return value, np.r_[design.T @ errors + penalty * weights, errors.sum()]

    result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x[:-1] / scale
    return np.r_[weights, result.x[-1] - mean @ weights]


def collect(groups):
    return tuple(np.concatenate(items) for items in zip(*groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path, nargs="+")
    args = parser.parse_args()
    sets = []
    for group in args.groups:
        paths = sorted(group.glob("*.npz"))
        if not paths:
            parser.error(f"No feature archives in {group}")
        sets.append(collect([examples(path) for path in paths]))
    if len(sets) > 1:
        for i, (x, y) in enumerate(sets):
            weights = fit(*collect(sets[:i] + sets[i+1:]))
            score = expit(x @ weights[:-1] + weights[-1])
            print(args.groups[i].name, len(y), "Brier score", float(np.mean((score - y)**2)))
    x, y = collect(sets)
    print(len(x), "windows")
    print(fit(x, y).tolist())


if __name__ == "__main__":
    main()
