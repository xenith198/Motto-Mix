"""Offline training on track-grouped beat features. No audio is exported.

Give each composition a folder of NPZ edge analyses, grouping alternate
recordings under the same name. No composition crosses validation folds.
For example, run python train_matching.py --task cues local/groups/*
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cue_rank import context, differences
from expression import character
from melody import singing


def read_edge(path):
    with np.load(path, allow_pickle=False) as data:
        if 'pulse' not in data:
            return None
        names = ('loud', 'attacks', 'stereo', 'bass_sustain', 'vocal', 'mix_pitches')
        return SimpleNamespace(**{k: data[k] for k in names}, downbeat=int(data['downbeat']),
                               melody=data.get('melody'),
                               pulse=SimpleNamespace(bpm=float(data['pulse'][0])))


def profiles(groups):
    result = []
    for name, edges in groups.items():
        for e in edges:
            ref = np.percentile(e.loud, 80)
            items = [character(e, slice(k, k+8), ref)
                     for k in range(e.downbeat, len(e.loud)-7, 8)]
            items = [v for v in items if v is not None and v[-1] >= -12]
            if len(items) >= 4:
                result.append((name, e.pulse.bpm, np.stack(items)))
    return result


def style_examples(groups):
    """Distinguish sections of one recording from tempo-neighbor distractors."""
    rng = np.random.default_rng(17)
    rows = profiles(groups)
    samples = []
    for name, bpm, x in rows:
        others = sorted((abs(np.log(speed/bpm)), j) for j, (key, speed, _) in enumerate(rows)
                        if key != name)
        if not others:
            raise ValueError("Need at least two compositions per fold")
        for i, a in enumerate(x):
            near = np.flatnonzero(abs(np.arange(len(x)) - i) >= 2)
            b = x[rng.choice(near)]
            other = rows[others[rng.integers(min(5, len(others)))][1]][2]
            c = other[rng.integers(len(other))]
            samples.append(abs(a-c) - abs(a-b))
    return np.stack(samples)


def continuations(edge):
    """Contrast genuine bar boundaries with displaced entrances in the same track.

    Use both nearby and distant alternatives, excluding any distractor that
    overlaps the outgoing window. Keep all examples from a recording together.
    """
    voice = singing(edge)
    ref = np.percentile(edge.loud, 80)
    starts = range(edge.downbeat + 8, len(edge.loud) - 7, 4)
    incoming = {k: context(edge, voice, k, ref, outgoing=False) for k in starts}
    for k in starts:
        left = context(edge, voice, k, ref, outgoing=True)
        right = incoming[k]
        if left is None or right is None or min(left.profile[-1], right.profile[-1]) < -14:
            continue
        correct = differences(left, right)
        for shift in (4, 16, 32, -24, -40):
            other = incoming.get(k + shift)
            if other is not None and other.profile[-1] >= -14:
                yield differences(left, other) - correct


def cue_examples(groups):
    rows = [row for edges in groups.values() for edge in edges for row in continuations(edge)]
    if not rows:
        raise ValueError("No usable beat-aligned continuations in " + ", ".join(groups))
    return np.vstack(rows)


def fit(x, penalty=0.08):
    """Pairwise logistic loss. Larger feature gaps cannot increase affinity."""
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("Need finite comparisons")
    scale = np.sqrt(np.mean(x*x, axis=0)).clip(0.01)
    design = x / scale

    def loss(w):
        z = -design @ w
        return (np.logaddexp(0, z).mean() + penalty * (w @ w) / 2,
                -(design.T @ expit(z)) / len(z) + penalty * w)

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, bounds=[(0, None)]*x.shape[1])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def train(groups, examples):
    names = sorted(groups)
    if len(names) < 10:
        raise ValueError("Need at least ten composition groups")
    outcomes = []
    # Continuation negatives are internal to each track, so extract once.
    if examples is cue_examples:
        groups = {n: cue_examples({n: groups[n]}) for n in names}

        def stack(subset):
            return np.vstack(list(subset.values()))

        examples = stack
    for fold in range(5):
        hold = set(names[fold::5])
        training = examples({n: groups[n] for n in names if n not in hold})
        test = examples({n: groups[n] for n in names if n in hold})
        margins = test @ fit(training)
        outcomes.extend((margins > 0) + 0.5 * (margins == 0))
    all_rows = examples({n: groups[n] for n in names})
    print(len(names), "groups,", len(all_rows), "comparisons, held-out preference", np.mean(outcomes))
    return fit(all_rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--task", choices=("style", "cues"), default="style")
    args = parser.parse_args()
    data = {}
    for folder in args.directories:
        edges = [e for p in sorted(folder.glob('*.npz')) if (e := read_edge(p)) is not None]
        if edges:
            data[str(folder)] = edges
    print(train(data, style_examples if args.task == "style" else cue_examples).round(7).tolist())
