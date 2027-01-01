"""Plan Motto-Mix only for eligible pairs. No audio rendering."""
from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class Plan:
    beats: int
    # Timeline shared by both tracks, including both boundaries.
    boundaries_s: tuple[float, ...]
    # Each ratio is output beat duration divided by input beat duration.
    stretch_a: tuple[float, ...]
    stretch_b: tuple[float, ...]


def propose(bpm_a: float, bpm_b: float, beats: int, *, flexibility: tuple[float, ...] = ()) -> Plan:
    """Share one tempo map. A positive weight per beat controls local movement.

    Higher flexibility puts more of the tempo change in that region.
    With no source analysis the public planner keeps its linear map.
    """
    if not all(isfinite(x) and x > 0 for x in (bpm_a, bpm_b)):
        raise ValueError("BPM must be positive and finite")
    if type(beats) is not int or beats < 1:
        raise ValueError("beats must be a positive integer")
    a, b = 60 / bpm_a, 60 / bpm_b
    if flexibility:
        if len(flexibility) != beats or beats < 3 or not all(
            isfinite(x) and 0 < x <= 1 for x in flexibility
        ):
            raise ValueError("Expected one flexibility in (0, 1] per beat")
        # Integrate a tapered rate of change between adjacent beats. The
        # first and last beats run at the native tempo of the dry masters.
        weights = []
        for i in range(1, beats):
            u = i / beats
            mobility = (flexibility[i-1] + flexibility[i]) / 2
            weights.append(u * (1 - u) * (.45 + .55 * mobility))
        total = sum(weights)
        phase = 0.
        values = [a]
        for w in weights[:-1]:
            phase += w
            values.append(a + (b-a) * phase / total)
        lengths = (*values, b)
    else:
        lengths = tuple(a + (b-a) * (i + .5) / beats for i in range(beats))
    edges = [0.]
    for length in lengths:
        edges.append(edges[-1] + length)
    return Plan(beats, tuple(edges), tuple(d/a for d in lengths), tuple(d/b for d in lengths))


@dataclass(frozen=True)
class ChangeTrack:
    reason: str

    @property
    def message(self) -> str:
        reasons = {
            "style_mismatch": "两首歌的风格差距较大",
            "unsupported_track": "曲目不支持混音",
            "unknown_compatibility": "无法确认两首歌是否适配",
            "unreliable_beats": "无法可靠识别拍点",
            "no_candidate": "未找到合适的转场位置",
        }
        return f"{reasons[self.reason]}，请换一首歌再试。"


Compatibility = Literal["compatible", "distant", "unsupported", "unknown"]


def plan_transition(bpm_a: float | None, bpm_b: float | None, *,
                    compatibility: Compatibility = "unknown",
                    reliable_beats: bool = False,
                    beats: tuple[int, ...] = (16, 32, 64)) -> ChangeTrack | tuple[Plan, ...]:
    """Use pair-level evidence. A tempo match alone never enables beat matching."""
    if compatibility != "compatible":
        reason = {"distant": "style_mismatch", "unsupported": "unsupported_track"}
        return ChangeTrack(reason.get(compatibility, "unknown_compatibility"))
    if not reliable_beats or any(x is None or not isfinite(x) or x <= 0
                                 for x in (bpm_a, bpm_b)):
        return ChangeTrack("unreliable_beats")
    if not beats:
        return ChangeTrack("no_candidate")
    return tuple(propose(bpm_a, bpm_b, n) for n in beats)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bpm_a", type=float)
    parser.add_argument("bpm_b", type=float)
    parser.add_argument("--beats", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--compatibility", default="unknown",
                        choices=("compatible", "distant", "unsupported", "unknown"))
    parser.add_argument("--reliable-beats", action="store_true",
                        help="Both tracks have reliable beat grids at the same metrical level")
    args = parser.parse_args()
    result = plan_transition(args.bpm_a, args.bpm_b, compatibility=args.compatibility,
                             reliable_beats=args.reliable_beats, beats=tuple(args.beats))
    if isinstance(result, ChangeTrack):
        raise SystemExit(result.message)
    for p in result:
        print(f"{p.beats:3d} beats  {p.boundaries_s[-1]:6.2f} s  "
              f"A {p.stretch_a[0]:.3f} → {p.stretch_a[-1]:.3f}  "
              f"B {p.stretch_b[0]:.3f} → {p.stretch_b[-1]:.3f}")
