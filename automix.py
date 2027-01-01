"""Render a short Motto-Mix transition from two local recordings."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import soundfile as sf
from mutagen.flac import FLAC

from motto_mix import analyze
from planner import ChangeTrack
from render import render
from separation import RATE, load_separator
from trackio import decode


def choose(tracks, model=None, both=False, *, timings=None, priority="end"):
    """Separate each edge once, then reuse it for every candidate duration."""
    def separate(edge, part):
        return model.separate(edge, RATE).accompaniment

    ranked = []
    rejected = []
    for first in (0, 1) if both else (0,):
        options = analyze(
            tracks[first], tracks[1 - first], first=first, priority=priority,
            separate=separate if model is not None else None, timings=timings,
        )
        if isinstance(options, ChangeTrack):
            rejected.append(options)
        else:
            ranked.extend(options)
    if not ranked:
        return rejected[0] if len(set(rejected)) == 1 else ChangeTrack("no_candidate")
    ranked.sort(key=lambda item: -item[0].score)
    return ranked


def save(path, audio, title):
    with path.open("xb") as f:
        sf.write(f, audio, RATE, format="FLAC", subtype="PCM_24")
    tags = FLAC(path)
    tags["TITLE"] = title
    tags["ALBUM"] = "Motto-Mix"
    tags.save()
    info = sf.info(path)
    if info.frames != len(audio) or info.channels != 2 or info.subtype != "PCM_24":
        raise OSError(f"Invalid output {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs=2)
    parser.add_argument("--model", type=Path, help="Optional local ONNX separator (default: stereo DSP)")
    parser.add_argument("--both-orders", action="store_true")
    parser.add_argument(
        "--priority", choices=("end", "best"), default="end",
        help="Prefer later exits from A (end) or rank by musical fit alone (best)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true", default=None, help="Force a spectral handoff")
    mode.add_argument(
        "--balanced",
        dest="sweep",
        action="store_false",
        default=None,
        help="Force the original band mix",
    )
    parser.add_argument(
        "--narrow-sweep",
        action="store_true",
        help="Experimentally delay upper treble on sweep strategies only",
    )
    parser.add_argument(
        "--no-energy", action="store_true", help="Disable beat-level gain correction"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    start = perf_counter()
    tracks = [decode(p) for p in args.inputs]
    decoded = perf_counter()
    model = load_separator(args.model) if args.model else None
    ready = perf_counter()
    timings = {
        "decode": decoded - start,
        "model_load": ready - decoded,
        "separation": 0.0,
        "stereo": 0.0,
    }
    ranked = choose(tracks, model, args.both_orders, timings=timings, priority=args.priority)
    selected = perf_counter()
    timings["analysis"] = selected - ready - timings["separation"] - timings["stereo"]
    if isinstance(ranked, ChangeTrack):
        raise SystemExit(f"{ranked.message} ({selected - start:.2f} s)")
    plan, left, right = ranked[0]
    i = plan.first
    mixed, stats = render(
        tracks[i],
        tracks[1 - i],
        left,
        right,
        plan,
        sweep=args.sweep,
        narrow=args.narrow_sweep,
        energy=not args.no_energy,
    )
    rendered = perf_counter()
    timings["render"] = rendered - selected
    length = f"{plan.phrase_seconds:.2f} s phrase" if plan.phrase_seconds else f"{plan.beats} beats"
    print(
        f"{len(ranked)} candidates, {length}, preview handoff at {stats['clip_switch_s']:.3f} s"
    )
    title = f"{args.inputs[i].stem} → {args.inputs[1 - i].stem}"
    args.out.mkdir(parents=True)
    save(args.out / "preview.flac", mixed, title + " (Motto-Mix)")
    saved = perf_counter()
    timings.update(export=saved - rendered, total=saved - start)
    print(" / ".join(f"{key} {value:.2f} s" for key, value in timings.items()))
    report = dict(
        priority=args.priority,
        timings_s=timings,
        separator=model.name if model is not None else "spatial_dsp",
        sweep=stats["strategy"] in ("sweep", "vocal_sweep"),
        switch_s=stats["clip_start_s"] + stats["clip_switch_s"],
        duration_s=len(mixed) / RATE,
        **stats,
        sections_a=[asdict(s) for s in plan.sections_a],
        sections_b=[asdict(s) for s in plan.sections_b],
        ranked=[
            {k: v for k, v in asdict(entry[0]).items() if k not in ("sections_a", "sections_b")}
            for entry in ranked
        ],
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
