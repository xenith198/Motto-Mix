# Motto-Mix

English | [简体中文](README.zh-CN.md)

Motto-Mix is an automatic mixing model for music players. Give it two tracks in playback order and it finds compatible phrases, aligns the beats, and renders a short stereo mix. It also tells your player exactly when to start the mix, switch the track information, and resume the second track.

The model uses digital signal processing and musical rules. The default setup requires no neural network weights. Your player handles decoding, queue management, and audio output.

[Python API](motto_mix.py) | [Command line](automix.py) | [Android demo](android/README.md)

## How the model chooses a mix

Motto-Mix searches the **second half of track A** and the **first half of track B**. It calculates each midpoint independently. For a four-minute track followed by a three-minute track, the search covers 2:00 to 4:00 in A and 0:00 to 1:30 in B.

The model typically overlaps 8, 16, or 32 beats. At a steady 120 BPM on both tracks, a 16-beat mix lasts eight seconds. When the arrangement calls for it, the model can let an instrumental outro resolve for another bar before bringing in B on the downbeat.

1. **Find beats and phrases.** The model estimates tempo and bar positions from note onsets, bass accents, and changes in energy. Harmony and vocal activity help identify phrase boundaries.
2. **Protect vocal lines.** The model compares the shared and differing parts of the stereo channels to estimate the center foreground and stereo width across frequency bands. It avoids overlapping strong vocal lines and tries to preserve complete phrases. Centered instruments can also register as foreground.
3. **Choose how to mix.** The model compares rhythmic accents, timbre, harmony, and loudness. It can lower the midrange of B’s backing to leave room for A’s vocal, or gradually move the bass from A to B and use a filter sweep to emphasize the next downbeat.
4. **Render the selected mix.** Rubber Band R3 follows a beat-by-beat timing map while preserving pitch. The model renders a single plan and does no post-render scoring.

Motto-Mix works best with stereo tracks that have a steady four-beat meter. Unreliable beats, incompatible styles, or a lack of suitable phrases produce a `ChangeTrack` result. Your player can keep playing A and suggest another track. The model never falls back to a standard crossfade.

## Preview a mix

Use Python 3.12 and a Rubber Band 3 shared library with the R3 engine. This example assumes Debian 12 with Python 3.12 already installed. Run it from the repository root.

```sh
sudo apt install librubberband2
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mix.txt
python automix.py A.flac B.flac --out demo-mix
```

Each stereo track must be at least 45 seconds long. Choose a new output directory. On success, `preview.flac` contains a 24-bit mix preview with a short lead-in and tail. `report.json` records cue positions, tempos, processing choices, and timings. The command keeps the input order by default. Add `--both-orders` to compare both directions.

The CLI defaults to stereo analysis. To use optional Breeze separation, install ONNX Runtime with `python -m pip install -r requirements-clarity.txt` and pass `--model /path/to/mss-model.onnx`. Model weights are not bundled.

## Integrate with your player

### 1. Prepare the mix in a background worker

Add the repository root to your Python module search path. Pass both complete tracks as NumPy arrays or memory maps. The model expects 44,100 Hz stereo `float32` PCM with shape `(frames, 2)`, left channel first, typically in the range -1 to 1. You can supply PCM directly from your own decoder.

The example uses the included decoder. In a player, start preparing the mix as soon as the next track is known, while A plays. Use a separate cache path for each job. Longer tracks generally take more time and cache space.

```python
from pathlib import Path

import numpy as np

from motto_mix import RATE, prepare
from planner import ChangeTrack
from trackio import decode

a = decode(Path("A.flac"))
b = decode(Path("B.flac"))
cache = Path("join.f32")

def show_cue(frame):
    print(f"Mix cue at {frame / RATE:.2f} s")

route = prepare(a, b, cache, on_cue=show_cue)
if isinstance(route, ChangeTrack):
    print(route.reason, route.message)
else:
    join = np.memmap(cache, mode="r", dtype="<f4", shape=(route.join_frames, 2))
    segments = (a[:route.start], join, b[route.resume:])
    print(route.choice.strategy, route.choice.beats, "beats")
    print(f"Track B takes over at {route.handoff / RATE:.2f} s")
```

`prepare` is synchronous and requires read access to both tracks in advance. Keep it off the audio callback thread. Use `on_cue` to mark the cue as soon as the model selects it. Enable seeking and cached playback only after `prepare` returns successfully. Handle exceptions from decoding, invalid PCM, missing native libraries, or failed writes by discarding the job’s cache.

### 2. Play all three segments on one timeline

Read the three array views in `segments` in order, one block at a time. If A is already playing, continue from its current position up to `start`. The cache contains headerless little-endian stereo float32 PCM at eight bytes per frame. Frame positions are zero-based. Divide by 44,100 to get seconds.

| Field | Unit | How to use it |
| --- | --- | --- |
| `start` | Output frame | Stop reading A and start reading the cache. The cache includes a short lead-in from A. |
| `cue` | Output frame | Mark the start of the mix. To seek there, read the cache from frame `cue - start`. |
| `handoff` | Output frame | Switch the title and artwork to B when it takes over. |
| `join_frames` | Frame count | The cache ends at output frame `start + join_frames`. |
| `resume` | Source frame in B | Continue reading B at this frame after the cache ends. |
| `choice.a_start` and `choice.b_start` | Source seconds | Inspect where each track enters the mix. |

The output length in frames is `start + join_frames + len(b) - resume`. Resuming at `choice.b_start` would repeat the part of B already in the cache. Use `join.f32` for continuous playback. The standalone `route.preview` has fades at both ends for export.

### 3. Handle changes to the queue

- When the next track changes, cancel the old job or discard its result so the player never uses a mix from a previous track pair.
- If the audio output has already passed `start`, keep playing A and offer a manual jump to the cue. Starting the cache from the beginning would repeat audio.
- When you receive `ChangeTrack`, inspect `reason` for `unsupported_track`, `unreliable_beats`, `style_mismatch`, or `no_candidate`. Use `message` for the built-in Chinese prompt or map the reason to a localized message.

## Android reference implementation

The [Android demo](android/README.md) uses Chaquopy to run the same Python model. [prepare.sh](android/prepare.sh) copies the model source and builds Rubber Band. See [app/build.gradle.kts](android/app/build.gradle.kts) for dependencies. The Kotlin bridge reads the JSON fields `handoffFrame` and `joinFrames`, which correspond to Python’s `handoff` and `join_frames`.

| File | Responsibility |
| --- | --- |
| [mobile.py](android/app/src/main/python/mobile.py) | Decode in blocks, resample, map the PCM cache, and call the model. |
| [Engine.kt](android/app/src/main/java/com/skyline/mottomix/Engine.kt) | Connect Kotlin and Python, forward progress and cues, and optionally run Breeze. |
| [Studio.kt](android/app/src/main/java/com/skyline/mottomix/Studio.kt) | Prepare mixes in the background and manage playback state. |
| [Timeline.kt](android/app/src/main/java/com/skyline/mottomix/Timeline.kt) | Play all three segments through one AudioTrack and handle seeks and missed cues. |

## License

Original Motto-Mix source code is licensed under the [Apache License 2.0](LICENSE). Third-party dependencies and optional model weights retain their own licenses.

The Android demo includes [Rubber Band](https://github.com/breakfastquay/rubberband/tree/2be46b0dffb13273a67396c77bc9278736bb03d2#licence). Under its upstream terms, distributing an APK containing this library requires compliance with the GPL, including providing corresponding source code, or an applicable commercial license.

The [public demo APK](https://github.com/xenith198/Motto-Mix/releases/tag/0.1.0-Preview) is distributed as a combined work under [GNU GPL v3](android/GPL-3.0.txt). The release includes the source for the demo and the version of Rubber Band used to build it.
