# REASSEMBLE → LeRobot v3 port

Scripts and notes used to convert the **REASSEMBLE** multimodal manipulation dataset
(TU Wien ASL) into a **LeRobot Dataset v3**, published at
**[`robot-lev/reassemble`](https://huggingface.co/datasets/robot-lev/reassemble)** (CC-BY-4.0).

This repo exists so the conversion is reproducible and the design tradeoffs are documented.
If you just want to *use* the data, grab the HF dataset above — you don't need anything here.

- **Original dataset:** https://researchdata.tuwien.ac.at/records/0ewrv-8cb44 (DOI [`10.48436/0ewrv-8cb44`](https://doi.org/10.48436/0ewrv-8cb44), CC-BY-4.0)
- **Paper:** [arXiv:2502.05086](https://arxiv.org/abs/2502.05086) · **Project:** https://tuwien-asl.github.io/REASSEMBLE_page/ · **Source code:** https://github.com/TUWIEN-ASL/REASSEMBLE
- **Result:** 149 episodes · 1,433,406 frames @ 30 fps · 4 video streams · Franka, contact-rich assembly/disassembly on the NIST board

## What's here

| File | Purpose |
|---|---|
| `scripts/port_reassemble.py` | Map one HDF5 recording → one LeRobot episode. Streaming, memory-lean. |
| `scripts/aggregate_reassemble.py` | Merge parallel shards into one dataset, renumber sidecars, build unified splits. |
| `reassemble_card.md` | The dataset card (pushed as the HF repo `README.md`). |
| `REASSEMBLE_to_LeRobot.html` | Interactive plan: source hunt, anatomy, schema, modalities, pipeline, caveats. Open in a browser. |

## Prerequisites

- A clone of [`huggingface/lerobot`](https://github.com/huggingface/lerobot) with the `dataset` extra installed (these scripts import `lerobot.datasets`). Drop `scripts/*.py` into `examples/port_datasets/` or run them against an installed `lerobot`.
- `ffmpeg` on `PATH` (video decode/encode and MP3 decoding with `--audio`).
- Python deps beyond lerobot: `h5py`, `soundfile`. With `uv`: `uv run --with h5py --with soundfile python scripts/port_reassemble.py ...`
- **Disk:** `data.zip` is ~59 GB; uncompressed total is ~264 GB. Do **not** bulk-unzip — the porter streams one h5 at a time from the zip.
- **RAM:** a few GB peak (streaming). The binding constraint when parallelising is RAM, not CPU.

## Getting the source

The dataset moved hosts. The canonical, resumable source is the **TU Wien researchdata** record
(plain HTTPS, no auth):

```bash
REC=0ewrv-8cb44
BASE=https://researchdata.tuwien.ac.at/api/records/$REC/files
for f in data.zip poses.zip splits.zip README.txt; do
  aria2c -x8 -s8 -o "$f" "$BASE/$f/content"   # or: curl -L -o "$f" "$BASE/$f/content"
done
unzip splits.zip      # train_split1 = 111 recordings, test_split1 = 37
# keep data.zip zipped — the porter reads h5 members directly from it
```

> Earlier breadcrumbs (a Synology QuickConnect NAS share, a now-empty Google Drive folder)
> are dead ends for headless download. Use the TU Wien record.

## Pipeline

### 1. Pilot (single recording)

```bash
uv run --with h5py --with soundfile python scripts/port_reassemble.py \
  --data-zip /path/to/data.zip \
  --splits-dir /path/to/splits \
  --repo-id you/reassemble_pilot \
  --fps 30 --limit 1 --raw-events --audio
```

### 2. Full port — parallel shards (recommended)

264 GB uncompressed → shard the ~149 recordings into N size-balanced groups (greedy by
uncompressed size) and run one detached worker per shard, each with `--names <stems...>`:

```bash
# worker i (repeat per shard, detached)
uv run --with h5py --with soundfile python scripts/port_reassemble.py \
  --data-zip /path/to/data.zip --splits-dir /path/to/splits \
  --repo-id you/reassemble_s0 \
  --fps 30 --raw-events --audio \
  --names 2025-01-09-10-00-00 2025-01-09-10-05-00 ...
```

Worker count is bounded by RAM, not cores (the largest recordings load ~2.4 GB event
arrays; each SVT encoder also spawns ~5 threads). On a 30 GB box, ~10 workers keeps swap flat.

### 3. Aggregate the shards

```bash
uv run python scripts/aggregate_reassemble.py \
  --num-shards 10 \
  --shard-prefix you/reassemble_s \
  --aggr-repo-id you/reassemble
```

Concatenates shards in order (global episode index = sum of prior shards' episodes + local),
**moves** the events/audio sidecars to their global indices, builds a unified `meta/splits.json`,
and validates `num_episodes == offset`.

### 4. Push + dataset card

```python
from pathlib import Path
from lerobot.datasets import LeRobotDataset

root = Path.home() / ".cache/huggingface/lerobot/you/reassemble"
ds = LeRobotDataset("you/reassemble", root=root)
ds.push_to_hub(private=False, license="cc-by-4.0",
               tags=["reassemble","contact-rich","manipulation","franka","force-torque","robotics","LeRobot"],
               upload_large_folder=True)
```

Then upload `reassemble_card.md` as the repo `README.md`:

```python
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="reassemble_card.md", path_in_repo="README.md",
                    repo_id="you/reassemble", repo_type="dataset",
                    commit_message="Add CC-BY dataset card")
```

## Conversion design & caveats

LeRobot v3 is fixed-fps and frame-aligned. Mapping a rich, multi-rate, multimodal HDF5 onto
that grid forces real tradeoffs — read these before relying on the data:

- **One recording = one (long-horizon) episode.** Per-frame `task` is the active high-level
  segment's language label, carried forward across gaps.
- **Master clock = hand-camera timestamps.** Every other sensor is **nearest-neighbour
  resampled** to 30 fps (no interpolation), matching the authors' RLDS converter. High-rate
  force/torque (~1.7 kHz measured, ~0.5 kHz base) is therefore **downsampled** in the frame stream.
- **Audio is not a frame feature.** LeRobot has no standalone audio slot and v3 packs several
  episodes per mp4, so audio is written as per-episode sidecars
  `audio/episode_XXXXXX/{hand,hama1,hama2}.wav`. With `--audio`, FFmpeg decodes the MP3
  bytes stored as integers in HDF5 to 16 kHz PCM_32 and preserves the channel count.
  The resulting WAVs have no verified start offset relative to video. The dataloader
  does not return audio. Regenerate sidecars written by the previous integer-copy
  path from the original HDF5 before use. Updating the code leaves existing files unchanged.
- **Raw events are not a frame feature.** The full sparse event stream is preserved losslessly
  as `events/episode_XXXXXX.npz` (`events`: N×3 int64, `timestamps`: N float64). The event-camera
  *render* is kept as the `event_cam` video.
- **Missing cameras are black-filled.** A few recordings drop a camera (e.g. `2025-01-10-16-17-40`
  has no hand cam — a known source issue). Those frames are black-filled so the schema stays consistent.
- **README vs. code disagreements:** introspect the real h5 before locking the feature schema. The
  source README mis-states some shapes (e.g. `measured_torque` is 3, not 7).

### Operational gotchas (hard-won)

- **`/tmp` may be tmpfs (RAM-backed).** Writing temp h5 extracts there eats RAM and overflows with
  `OSError: [Errno 28] No space left on device`. The porter extracts zip members to a `_porttmp`
  dir on the **real** disk next to `data.zip`, not `/tmp`.
- **`upload_large_folder` can stall** on a hung HTTPS connection (flat bytes, one worker stuck
  "pre-uploading", the rest "waiting"). It is resumable: `pkill` the push and relaunch — already-hashed
  files are skipped.

## Final schema (summary)

| key | dtype | shape | notes |
|---|---|---|---|
| `observation.images.{hand,hama1,hama2}` | video | 480×640×3 | RGB |
| `observation.images.event_cam` | video | 260×346×3 | DAVIS render |
| `observation.state` | float32 | (36,) | joint pos/vel/eff (7×3) + gripper (2) + EE pose (7) + EE vel (6) |
| `observation.force` / `observation.torque` | float32 | (3,) | measured |
| `observation.force.base` / `observation.torque.base` | float32 | (3,) | bias-compensated |
| `action` | float32 | (9,) | **next** absolute EE target: pose (7) + gripper (2) |
| `segment.success` | bool | (1,) | active segment succeeded |
| `segment.index` | int64 | (1,) | high-level segment index |

Splits (author-preserved, in `meta/splits.json`): **train = 111, test = 37**, 1 unassigned.

## License & attribution

- **Code in this repo:** Apache-2.0 (derived from lerobot's `examples/port_datasets/port_droid.py`). See `LICENSE`.
- **The dataset itself:** CC-BY-4.0, inherited from the original REASSEMBLE release. You must credit the authors:

> Sliwowski, Daniel Jan; Jadav, Shail; Stanovcic, Sergej; Orbik, Jędrzej; Heidersberger, Johannes; Lee, Dongheui.
> *REASSEMBLE: A Multimodal Dataset for Contact-rich Robotic Assembly and Disassembly.* TU Wien, 2025. DOI: 10.48436/0ewrv-8cb44.

```bibtex
@misc{sliwowski2025reassemble,
  title         = {REASSEMBLE: A Multimodal Dataset for Contact-rich Robotic Assembly and Disassembly},
  author        = {Sliwowski, Daniel Jan and Jadav, Shail and Stanovcic, Sergej and Orbik, J\k{e}drzej and Heidersberger, Johannes and Lee, Dongheui},
  year          = {2025},
  eprint        = {2502.05086},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48436/0ewrv-8cb44},
  url           = {https://researchdata.tuwien.ac.at/records/0ewrv-8cb44}
}
```

*This is an unofficial, community reformatting. It reorganizes and resamples the data; refer to the
original TU Wien record for the authoritative, full-rate source.*

### Audio regression check

Run `python -m unittest discover -s tests` from this repository. Set
`REASSEMBLE_AUDIO_H5` to an original REASSEMBLE HDF5 recording to also compare
sample counts and channels against a PyAV decode. No downloads are performed.
