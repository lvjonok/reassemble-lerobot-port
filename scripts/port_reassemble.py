#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Port the REASSEMBLE dataset (TU Wien ASL) to LeRobot Dataset v3.

Source: https://researchdata.tuwien.ac.at/records/0ewrv-8cb44 (DOI 10.48436/0ewrv-8cb44, CC-BY-4.0)
Paper:  https://arxiv.org/abs/2502.05086

REASSEMBLE stores one HDF5 per recording session. Each h5 holds encoded video
blobs (3 RGB cams + 1 event-camera render), MP3 bytes in integer arrays, a sparse event
stream, multi-rate proprioception + force/torque, and hierarchical action-segment
annotations. We map ONE h5 -> ONE LeRobot episode (long-horizon preserved), with
per-frame ``task`` taken from the active high-level segment.

All sensors are resampled by nearest-neighbour onto a uniform ``--fps`` grid whose
master clock is the hand-camera timestamps (matching the authors' RLDS converter).

Heavy/non-frame modalities (raw events, audio, native-rate force/torque) are written
as per-episode SIDECARS next to the dataset, since LeRobot has no native slot for a
sparse event stream or standalone audio (and v3 chunks several episodes per mp4).

Memory note: the h5 video *blobs* are tiny (~1 MB); only the *decoded* frames are
large. Because each camera's nearest-source index is monotonic in grid time, we
stream-decode all cameras in lockstep (holding ~1 frame per camera) instead of
materialising whole videos. Combined with temp-file extraction (lazy h5 reads) and
freeing each sidecar immediately, peak RAM stays at a few GB even for the largest
multi-GB recordings.
"""

import argparse
import gc
import io
import json
import logging
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

REASSEMBLE_ROBOT_TYPE = "franka"

# LeRobot video key -> h5 dataset key (timestamps share the same h5 key name)
VIDEO_KEYS = {
    "observation.images.hand": "hand",
    "observation.images.hama1": "hama1",
    "observation.images.hama2": "hama2",
    "observation.images.event_cam": "capture_node-camera-image",
}
# default (H, W) per camera — used when a recording is missing that camera, so the
# schema stays identical across shards (required for aggregate_datasets) and missing
# cameras can be black-filled. REASSEMBLE resolutions: RGB 480x640, DAVIS event 260x346.
DEFAULT_VIDEO_HW = {
    "hand": (480, 640),
    "hama1": (480, 640),
    "hama2": (480, 640),
    "capture_node-camera-image": (260, 346),
}
# master clock preference (first present camera wins); some recordings lack `hand`.
MASTER_CLOCK_PREFERENCE = ["hand", "hama1", "hama2", "capture_node-camera-image"]
AUDIO_KEYS = {"hand": "hand_audio", "hama1": "hama1_audio", "hama2": "hama2_audio"}
AUDIO_SAMPLE_RATE = 16000  # WAV output rate, independent of the source codec rate
# robot_state arrays concatenated (in order) into observation.state
STATE_PARTS = ["joint_positions", "joint_velocities", "joint_efforts", "gripper_positions", "pose", "velocity"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("port_reassemble")


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _nearest_idx(src_ts: np.ndarray, query_ts: np.ndarray) -> np.ndarray:
    """Index into (sorted) ``src_ts`` of the nearest entry for each ``query_ts``.

    Monotonic non-decreasing when both inputs are sorted (relied on for streaming decode).
    """
    idx = np.searchsorted(src_ts, query_ts)
    idx = np.clip(idx, 1, len(src_ts) - 1)
    left, right = src_ts[idx - 1], src_ts[idx]
    idx = idx - ((query_ts - left) < (right - query_ts))
    return np.clip(idx, 0, len(src_ts) - 1).astype(np.int64)


def _open_video(h5, h5key):
    import av

    blob = h5[h5key][()]
    data = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
    return av.open(io.BytesIO(data))


def _frame_iter(container):
    for frame in container.decode(video=0):
        yield frame.to_ndarray(format="rgb24")


def _read_segments(h5) -> list[dict]:
    si = h5["segments_info"]
    segs = []
    for name in sorted(si.keys(), key=lambda x: int(x)):
        s = si[name]
        text = s["text"][()]
        segs.append(
            {
                "start": float(np.asarray(s["start"])),
                "end": float(np.asarray(s["end"])),
                "success": bool(np.asarray(s["success"])),
                "index": int(np.asarray(s["index"])) if "index" in s else int(name),
                "text": text.decode() if isinstance(text, bytes) else str(text),
            }
        )
    return segs


def _active_segment(segments: list, t: float) -> dict | None:
    """Segment active at time ``t``; in inter-segment gaps, carry forward the last
    started segment (or the first segment before the recording's first start)."""
    if not segments:
        return None
    for s in segments:
        if s["start"] <= t <= s["end"]:
            return s
    started = [s for s in segments if s["start"] <= t]
    return started[-1] if started else segments[0]


# --------------------------------------------------------------------------------------
# Feature schema (built once, from the first recording)
# --------------------------------------------------------------------------------------
def build_features(h5) -> dict:
    rs = h5["robot_state"]

    def ncols(key):
        return int(np.asarray(rs[key]).shape[1])

    state_dim = sum(ncols(k) for k in STATE_PARTS)
    features = {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
        "observation.state.joint_position": {"dtype": "float32", "shape": (ncols("joint_positions"),), "names": None},
        "observation.state.gripper_position": {"dtype": "float32", "shape": (ncols("gripper_positions"),), "names": None},
        "observation.state.ee_pose": {"dtype": "float32", "shape": (ncols("pose"),), "names": None},
        "observation.force": {"dtype": "float32", "shape": (ncols("measured_force"),), "names": None},
        "observation.torque": {"dtype": "float32", "shape": (ncols("measured_torque"),), "names": None},
        "observation.force.base": {"dtype": "float32", "shape": (ncols("compensated_base_force"),), "names": None},
        "observation.torque.base": {"dtype": "float32", "shape": (ncols("compensated_base_torque"),), "names": None},
        "action": {"dtype": "float32", "shape": (ncols("pose") + ncols("gripper_positions"),), "names": None},
        "segment.success": {"dtype": "bool", "shape": (1,), "names": None},
        "segment.index": {"dtype": "int64", "shape": (1,), "names": None},
    }
    # always include all cameras (peek real H,W if present, else use defaults) so the
    # feature schema is identical across shards even when some recordings lack a camera.
    for lerobot_key, h5key in VIDEO_KEYS.items():
        if h5key in h5:
            c = _open_video(h5, h5key)
            try:
                first = next(_frame_iter(c))
            finally:
                c.close()
            hw = (int(first.shape[0]), int(first.shape[1]))
        else:
            hw = DEFAULT_VIDEO_HW[h5key]
        features[lerobot_key] = {
            "dtype": "video",
            "shape": (hw[0], hw[1], 3),
            "names": ["height", "width", "channels"],
        }
    return features


# --------------------------------------------------------------------------------------
# Per-episode work
# --------------------------------------------------------------------------------------
def _resampled_state(h5, grid):
    ts = h5["timestamps"]
    rs = h5["robot_state"]

    def rs_at(key):
        src_ts = np.asarray(ts[key], dtype=np.float64).ravel()
        return np.asarray(rs[key], dtype=np.float64)[_nearest_idx(src_ts, grid)]

    parts = {k: rs_at(k) for k in STATE_PARTS}
    state = np.concatenate([parts[k] for k in STATE_PARTS], axis=1).astype(np.float32)
    out = {
        "observation.state": state,
        "observation.state.joint_position": parts["joint_positions"].astype(np.float32),
        "observation.state.gripper_position": parts["gripper_positions"].astype(np.float32),
        "observation.state.ee_pose": parts["pose"].astype(np.float32),
        "observation.force": rs_at("measured_force").astype(np.float32),
        "observation.torque": rs_at("measured_torque").astype(np.float32),
        "observation.force.base": rs_at("compensated_base_force").astype(np.float32),
        "observation.torque.base": rs_at("compensated_base_torque").astype(np.float32),
    }
    # action = next absolute [ee_pose, gripper]; final frame repeats last
    action_full = np.concatenate([parts["pose"], parts["gripper_positions"]], axis=1).astype(np.float32)
    out["action"] = np.vstack([action_full[1:], action_full[-1:]])
    return out


def add_episode(dataset, h5, fps: int):
    """Stream one recording into the current LeRobot episode. Returns frame count."""
    ts = h5["timestamps"]
    # master clock: prefer hand, else the first available camera (some recordings lack hand)
    master = next((k for k in MASTER_CLOCK_PREFERENCE if k in h5 and k in ts), None)
    if master is None:
        raise KeyError("no usable camera timestamps for master clock")
    master_ts = np.asarray(ts[master], dtype=np.float64).ravel()
    t0, t1 = master_ts[0], master_ts[-1]
    n = max(int((t1 - t0) * fps) + 1, 2)
    grid = t0 + np.arange(n) / fps

    state = _resampled_state(h5, grid)
    segments = _read_segments(h5)

    # schema video keys (all cameras); decode present ones, black-fill missing ones
    video_hw = {k: (v["shape"][0], v["shape"][1]) for k, v in dataset.meta.features.items() if v["dtype"] == "video"}
    present = {lk: VIDEO_KEYS[lk] for lk in video_hw if VIDEO_KEYS.get(lk) in h5}
    black = {lk: np.zeros((hw[0], hw[1], 3), dtype=np.uint8) for lk, hw in video_hw.items()}
    vid_idx, decoders, cur_idx, cur_frame = {}, {}, {}, {}
    for lk, hk in present.items():
        cam_ts = np.asarray(ts[hk], dtype=np.float64).ravel() if hk in ts else None
        vid_idx[lk] = _nearest_idx(cam_ts, grid) if (cam_ts is not None and len(cam_ts) > 1) else None
        decoders[lk] = _frame_iter(_open_video(h5, hk))
        cur_idx[lk] = -1
        cur_frame[lk] = None
    # camera without usable timestamps: spread its frames uniformly over the grid
    for lk in present:
        if vid_idx[lk] is None:
            frames = list(decoders[lk])
            src_ts = np.linspace(t0, t1, len(frames))
            vid_idx[lk] = _nearest_idx(src_ts, grid)
            decoders[lk] = iter(frames)

    for i in range(n):
        seg = _active_segment(segments, grid[i])
        frame = {
            "observation.state": state["observation.state"][i],
            "observation.state.joint_position": state["observation.state.joint_position"][i],
            "observation.state.gripper_position": state["observation.state.gripper_position"][i],
            "observation.state.ee_pose": state["observation.state.ee_pose"][i],
            "observation.force": state["observation.force"][i],
            "observation.torque": state["observation.torque"][i],
            "observation.force.base": state["observation.force.base"][i],
            "observation.torque.base": state["observation.torque.base"][i],
            "action": state["action"][i],
            "segment.success": np.array([seg["success"] if seg else False]),
            "segment.index": np.array([seg["index"] if seg else -1], dtype=np.int64),
            "task": seg["text"] if seg else "no action",
        }
        for lk, hw in video_hw.items():
            if lk in present:
                target = int(vid_idx[lk][i])
                while cur_idx[lk] < target:
                    try:
                        cur_frame[lk] = next(decoders[lk])
                    except StopIteration:
                        break
                    cur_idx[lk] += 1
                frame[lk] = cur_frame[lk] if cur_frame[lk] is not None else black[lk]
            else:
                frame[lk] = black[lk]  # recording missing this camera
        dataset.add_frame(frame)
    return n


def _write_audio(values, path: Path):
    """REASSEMBLE stores one encoded MP3 byte per integer."""
    import soundfile as sf

    values = np.asarray(values)
    if (
        values.ndim != 1
        or not values.size
        or values.dtype.kind not in "iu"
        or values.min() < 0
        or values.max() > 255
    ):
        raise ValueError(f"{path}: expected a nonempty vector of MP3 bytes")

    # Preserve the source channels. Decode before resampling, without changing
    # the length to fit any camera clock. Publish only after successful decode.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / "audio.wav"
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-xerror",
                "-protocol_whitelist", "pipe", "-f", "mp3", "-i", "pipe:0",
                "-map", "0:a:0", "-map_metadata", "-1",
                "-ar", str(AUDIO_SAMPLE_RATE), "-c:a", "pcm_s32le", str(pending),
            ],
            input=values.astype(np.uint8, copy=False).tobytes(),
            stderr=subprocess.PIPE,
        )
        if result.returncode:
            detail = result.stderr.decode(errors="replace").strip()
            raise ValueError(f"{path}: MP3 decode failed: {detail}")
        info = sf.info(pending)
        if not info.frames or info.samplerate != AUDIO_SAMPLE_RATE or info.subtype != "PCM_32":
            raise ValueError(f"{path}: invalid decoded WAV")
        pending.replace(path)


def write_sidecars(root: Path, ep_idx: int, h5, raw_events: bool, audio: bool):
    """Write heavy modalities straight from h5 to disk, freeing each immediately."""
    if raw_events and "events" in h5:
        d = root / "events"
        d.mkdir(parents=True, exist_ok=True)
        ev = np.asarray(h5["events"])
        ev_ts = np.asarray(h5["timestamps"]["events"]).ravel() if "events" in h5["timestamps"] else None
        np.savez_compressed(d / f"episode_{ep_idx:06d}.npz", events=ev, timestamps=ev_ts)
        del ev, ev_ts
        gc.collect()
    if audio:
        d = root / "audio" / f"episode_{ep_idx:06d}"
        for cam, key in AUDIO_KEYS.items():
            if key in h5:
                d.mkdir(parents=True, exist_ok=True)
                _write_audio(h5[key], d / f"{cam}.wav")
        gc.collect()


# --------------------------------------------------------------------------------------
# Source iteration (dir or zip, streamed one file at a time, temp-file extraction)
# --------------------------------------------------------------------------------------
def iter_h5(raw_dir: Path | None, data_zip: Path | None, names: list[str] | None):
    import h5py

    if raw_dir is not None:
        files = sorted(raw_dir.glob("*.h5"))
        if names:
            files = [f for f in files if f.stem in names]
        for f in files:
            with h5py.File(f, "r") as h:
                yield f.stem, h
    else:
        # IMPORTANT: extract to REAL DISK next to the zip, not the default /tmp which is
        # often tmpfs (RAM-backed) -> would defeat lazy reads, eat RAM and overflow.
        tmp_dir = data_zip.parent / "_porttmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(data_zip) as z:
            members = sorted(m for m in z.namelist() if m.endswith(".h5"))
            for m in members:
                stem = Path(m).stem
                if names and stem not in names:
                    continue
                # extract to a temp file on disk -> h5py reads lazily, no giant RAM buffer
                with tempfile.NamedTemporaryFile(suffix=".h5", dir=tmp_dir, delete=True) as tmp:
                    with z.open(m) as src:
                        while True:
                            chunk = src.read(1 << 24)  # 16 MiB
                            if not chunk:
                                break
                            tmp.write(chunk)
                    tmp.flush()
                    with h5py.File(tmp.name, "r") as h:
                        yield stem, h


def _load_splits(splits_dir: Path | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if splits_dir is None:
        return mapping
    for split in ("train", "test"):
        for f in splits_dir.glob(f"{split}_split*.txt"):
            for line in f.read_text().splitlines():
                if line.strip():
                    mapping[line.strip()] = split
    return mapping


def port_reassemble(
    repo_id: str,
    raw_dir: Path | None = None,
    data_zip: Path | None = None,
    splits_dir: Path | None = None,
    fps: int = 30,
    limit: int | None = None,
    names: list[str] | None = None,
    raw_events: bool = False,
    audio: bool = False,
    push_to_hub: bool = False,
):
    from lerobot.datasets import LeRobotDataset

    splits = _load_splits(splits_dir)
    episode_splits: dict[int, dict] = {}
    dataset = None
    count = 0
    for stem, h in iter_h5(raw_dir, data_zip, names):
        log.info("episode %d <- %s", count, stem)
        if dataset is None:
            features = build_features(h)
            log.info("FEATURES: %s", {k: v.get("shape", v["dtype"]) for k, v in features.items()})
            dataset = LeRobotDataset.create(repo_id=repo_id, robot_type=REASSEMBLE_ROBOT_TYPE, fps=fps, features=features)
        n = add_episode(dataset, h, fps)
        # parallel_encoding spawns a per-camera process pool; disable it so many shard
        # workers can run side-by-side without multiplying RAM/subprocesses.
        dataset.save_episode(parallel_encoding=False)
        write_sidecars(dataset.root, count, h, raw_events, audio)
        episode_splits[count] = {"recording": stem, "split": splits.get(stem, "unassigned")}
        log.info("  saved %d frames (split=%s)", n, episode_splits[count]["split"])
        count += 1
        gc.collect()
        if limit and count >= limit:
            break

    if dataset is None:
        raise RuntimeError("no episodes were produced")
    dataset.finalize()
    (dataset.root / "meta").mkdir(parents=True, exist_ok=True)
    (dataset.root / "meta" / "splits.json").write_text(json.dumps(episode_splits, indent=2))
    log.info("done: %d episodes -> %s", count, dataset.root)
    if push_to_hub:
        dataset.push_to_hub(tags=["reassemble", "contact-rich", "franka"], private=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw-dir", type=Path, help="Directory of *.h5 recordings")
    src.add_argument("--data-zip", type=Path, help="data.zip to stream h5 from (no full extraction)")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--splits-dir", type=Path, default=None, help="Dir with train_split*.txt / test_split*.txt")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--limit", type=int, default=None, help="Only port the first N recordings (pilot)")
    p.add_argument("--names", nargs="*", default=None, help="Only these recording stems")
    p.add_argument("--raw-events", action="store_true", help="Write full raw event sidecars (large)")
    p.add_argument("--audio", action="store_true", help="Decode MP3 to 16 kHz WAV sidecars (requires ffmpeg)")
    p.add_argument("--push-to-hub", action="store_true")
    args = p.parse_args()
    port_reassemble(
        repo_id=args.repo_id,
        raw_dir=args.raw_dir,
        data_zip=args.data_zip,
        splits_dir=args.splits_dir,
        fps=args.fps,
        limit=args.limit,
        names=args.names,
        raw_events=args.raw_events,
        audio=args.audio,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
