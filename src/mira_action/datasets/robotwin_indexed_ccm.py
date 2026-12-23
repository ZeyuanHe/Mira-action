"""Read accepted multi-task RGB/CCM episodes directly from versioned HDF5 indices."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "click_bell",
    "dump_bin_bigbin",
    "move_playingcard_away",
    "lift_pot",
    "place_burger_fries",
    "place_can_basket",
)
CANONICAL_REST_ID = "cec0e92b88b36b7cad8f86a9c65a364e06c8412136b6f350675ec66498a08a7d"


@dataclass(frozen=True)
class IndexedEpisode:
    variant: str
    task: str
    episode_id: int
    hdf5: Path
    frames: int
    prompt: str
    task_index: int
    fps: float = 15.0  # Preserve existing training preview FPS, not physics timestamps.
    # The indexed prompt above is provenance, not the sampled training label.
    prompt_pool: tuple[str, ...] = ()


def load_instruction_pool(hdf5, variant):
    """Cache this replay's candidates; clean=seen, random=seen+unseen.

    Sampling happens on every window access. Never fall back to a fixed index
    label or another episode's annotations.
    """
    if variant not in ("clean", "random", "real"):
        raise ValueError(f"Unknown instruction variant: {variant!r}")
    with h5py.File(hdf5, "r") as handle:
        if "metadata/json" not in handle:
            raise ValueError(f"Missing instruction metadata: {hdf5}")
        metadata = json.loads(handle["metadata/json"][()])
    instructions = metadata.get("instructions")
    if not isinstance(instructions, dict):
        raise ValueError(f"Expected seen/unseen instruction pools: {hdf5}")
    pool = []
    for split in ("seen",) if variant in ("clean", "real") else ("seen", "unseen"):
        options = instructions.get(split, [])
        if not isinstance(options, list) or any(
            not isinstance(text, str) or not text.strip() for text in options
        ):
            raise ValueError(f"Invalid {split} instruction pool: {hdf5}")
        pool.extend(options)
    if not pool:
        raise ValueError(f"Empty {variant} instruction pool: {hdf5}")
    return tuple(pool)


class WindowIndex:
    """Compact random-access (episode, start) lookup, without millions of tuples."""

    def __init__(self, episodes, span, stride):
        self.stride = stride
        self.ends = []
        total = 0
        for episode in episodes:
            total += (episode.frames - span) // stride + 1
            self.ends.append(total)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        previous = self.ends[episode - 1] if episode else 0
        return episode, (index - previous) * self.stride

    def frame_indices(self, index, num_frames, frame_stride):
        """Requested timestamps; each caller applies its own padding policy."""
        episode, start = self[index]
        return episode, start + np.arange(num_frames, dtype=np.int64) * frame_stride


def ccm_to_model_pixels(xyz, valid):
    """Same coordinate image convention as canonical_xyz, without MP4 compression.

    HDF5 stores per-arm encoded RGB minus 0.5. Do not normalize twice.
    Invalid pixels are black; NaN is permitted only outside the validity mask.
    """
    valid = np.asarray(valid, dtype=bool)
    if xyz.shape != (*valid.shape, 3):
        raise ValueError("CCM and ccm_valid shapes disagree")
    if not np.isfinite(xyz[valid]).all():
        raise ValueError("Non-finite CCM at a valid pixel")
    pixels = np.clip((np.nan_to_num(xyz) + 0.5) * 255, 0, 255).astype(np.uint8)
    pixels[~valid] = 0
    return pixels


class IndexedRoboTwinRGBCCMDataset(Dataset):
    """Window-uniform clean+random mixing; each accepted episode occurs once.

    index_files maps a variant to its dataset_index.json. Every window access
    draws one instruction from that episode's embedded metadata: clean uses
    seen; random uses seen + unseen. One prompt conditions the entire clip.
    Neither dataset discovery by glob nor preview-video decoding is used.
    """

    def __init__(
        self,
        index_files,
        tasks=TASKS,
        cameras=("head_camera", "left_camera", "right_camera"),
        num_frames=9,
        frame_stride=4,
        window_stride=1,
        video_size=(384, 320),
        canonical_rest_id=CANONICAL_REST_ID,
        pad_tail=True,
        embodiment="aloha-agilex",
        embodiment_rest_ids=None,
        allow_custom_camera=False,
    ):
        for name, value in (
            ("num_frames", num_frames),
            ("frame_stride", frame_stride),
            ("window_stride", window_stride),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if num_frames < 5 or num_frames % 4 != 1:
            raise ValueError("num_frames must be >=5 and T%4==1")
        if isinstance(tasks, str) or not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("tasks must be a nonempty unique sequence")
        if (
            isinstance(cameras, str)
            or len(cameras) not in (1, 3)
            or len(set(cameras)) != len(cameras)
        ):
            raise ValueError("cameras must contain one or three distinct names")
        if len(video_size) != 2 or any(int(s) != s or s <= 0 or s % 16 for s in video_size):
            raise ValueError("video_size must be positive multiples of 16")
        if len(cameras) == 3 and video_size[0] % 3:
            raise ValueError("Three-view height must be divisible by 3")
        if not hasattr(index_files, "items") or not index_files:
            raise ValueError("index_files must map split names to JSON indices")
        if not isinstance(pad_tail, bool):
            raise TypeError("pad_tail must be bool")
        self.embodiment = embodiment
        self.embodiment_rest_ids = dict(embodiment_rest_ids or {embodiment: canonical_rest_id})
        self.pad_tail = pad_tail
        self.num_frames, self.frame_stride = num_frames, frame_stride
        self.video_size = tuple(video_size)
        self.cameras = tuple(cameras)
        self.episodes = []
        self.index_sha256 = {}
        self.counts = Counter()
        keys, files, prompts = set(), set(), {}
        span = 1 + (num_frames - 1) * frame_stride
        for variant, index_file in sorted(index_files.items()):
            path = Path(index_file)
            content = path.read_bytes()
            self.index_sha256[str(path)] = hashlib.sha256(content).hexdigest()
            rows = json.loads(content)
            if not isinstance(rows, list):
                raise ValueError(f"Expected JSON list: {path}")
            found = set()
            for row in sorted(rows, key=lambda r: (r["task"], int(r["episode"]))):
                task = row["task"]
                if task not in tasks:
                    continue
                found.add(task)
                body = row.get("embodiment")
                key = (variant, body, task, int(row["episode"]))
                hdf5 = (path.parent / row["hdf5"]).resolve()
                custom = (
                    allow_custom_camera
                    and variant == "clean"
                    and row.get("variant") == "clean_custom_camera"
                )
                if row.get("variant", variant) != variant and not custom:
                    raise ValueError(f"Variant disagrees with index: {key}")
                if key in keys or str(hdf5) in files:
                    raise ValueError(f"Duplicate indexed episode or HDF5: {key}")
                if body not in self.embodiment_rest_ids or row.get("canonical_policy") != "fixed":
                    raise ValueError(f"Expected fixed-canonical {embodiment}: {key}")
                if row.get("canonical_rest_id") != self.embodiment_rest_ids[body]:
                    raise ValueError(f"Canonical rest ID mismatch: {key}")
                accepted = row.get("task_success") is True and row.get("arrays_verified") is True
                if not accepted:
                    raise ValueError(f"Unaccepted episode in training index: {key}")
                if not set(cameras).issubset(row["cameras"]):
                    raise ValueError(f"Missing cameras: {key}")
                if not hdf5.is_absolute() or not hdf5.is_file():
                    raise FileNotFoundError(hdf5)
                frames = int(row["frames"])
                # Match OpenWAM's t+1 start rule: 0..frames-2. A short
                # episode is valid when at least one raw future frame exists.
                required_frames = 2 if self.pad_tail else span
                if frames < required_frames:
                    raise ValueError(
                        f"Episode {key} has {frames} frames; window requires {required_frames}"
                    )
                prompt = row.get("instruction")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Missing instruction: {key}")
                prompt_pool = load_instruction_pool(hdf5, variant)
                if "seen" in row:
                    if (
                        variant != "clean"
                        or not isinstance(row["seen"], list)
                        or not row["seen"]
                        or not all(isinstance(p, str) and p.strip() for p in row["seen"])
                    ):
                        raise ValueError(f"Invalid clean instruction pool for {key}")
                    with h5py.File(hdf5, "r") as handle:
                        case = json.loads(handle["metadata/json"][()])["case"]
                    if (case["task"], case["episode"], case["seed"]) != (
                        task,
                        key[-1],
                        row["seed"],
                    ):
                        raise ValueError(f"Episode mismatch for {key}")
                    prompt_pool = tuple(row["seen"])
                task_index = prompts.setdefault(prompt, len(prompts))
                for candidate in prompt_pool:
                    prompts.setdefault(candidate, len(prompts))
                self.episodes.append(
                    IndexedEpisode(
                        variant,
                        task,
                        key[-1],
                        hdf5,
                        frames,
                        prompt,
                        task_index,
                        prompt_pool=prompt_pool,
                    )
                )
                self.counts[(variant, task)] += 1
                keys.add(key)
                files.add(str(hdf5))
            if set(tasks) != found:
                raise ValueError(f"Missing tasks in {path}: {sorted(set(tasks) - found)}")
        self.prompt_to_task_index = prompts
        self.tasks = {index: prompt for prompt, index in prompts.items()}
        self.windows = WindowIndex(self.episodes, 2 if self.pad_tail else span, window_stride)
        if not self.episodes:
            raise ValueError("No accepted episodes selected")

    def __len__(self):
        return len(self.windows)

    def inventory(self):
        return dict(
            episodes=len(self.episodes),
            windows=len(self),
            counts={
                f"{split}/{task}": count for (split, task), count in sorted(self.counts.items())
            },
            index_sha256=self.index_sha256,
            num_frames=self.num_frames,
            frame_stride=self.frame_stride,
            window_stride=self.windows.stride,
            video_size=self.video_size,
            pad_tail=self.pad_tail,
            embodiment=self.embodiment,
            embodiment_rest_ids=self.embodiment_rest_ids,
            sampling=(
                "uniform starts 0..frames-2; repeat episode-last RGB/CCM; video_mask=True only at real requested timestamps"
                if self.pad_tail
                else "uniform complete windows across all accepted episodes"
            ),
            instruction_sampling=dict(
                granularity="per_window_access",
                clean="seen",
                random="seen+unseen",
                real="seen",
                source="episode HDF5 metadata/json instructions",
                candidate_entries=sum(len(ep.prompt_pool) for ep in self.episodes),
            ),
            validation="training-set preview, not held-out evaluation",
        )

    def sample_prompt(self, episode_index):
        """Use the DataLoader worker's seeded RNG; no episode/window prompt cache."""
        return random.choice(self.episodes[episode_index].prompt_pool)

    def _mosaic(self, views):
        height, width = self.video_size
        sizes = (
            [(height, width)]
            if len(views) == 1
            else [(height * 2 // 3, width), (height // 3, width // 2), (height // 3, width // 2)]
        )
        resized = []
        for frames, size in zip(views, sizes):
            video = (
                torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
            )
            resized.append(
                F.interpolate(
                    video, size=size, mode="bilinear", align_corners=False, antialias=True
                )
            )
        video = (
            resized[0]
            if len(resized) == 1
            else torch.cat([resized[0], torch.cat(resized[1:], dim=-1)], dim=-2)
        )
        return video.permute(1, 0, 2, 3).contiguous()

    def __getitem__(self, index):
        ep_index, requested = self.windows.frame_indices(index, self.num_frames, self.frame_stride)
        episode = self.episodes[ep_index]
        video_mask = requested < episode.frames
        indices = np.minimum(requested, episode.frames - 1)
        # Preserve the actual episode-last frame (not the last stride-aligned
        # frame). Repeated frames condition the model but carry no new labels.
        rgbs, ccms = [], []
        # Per-item handles are safe with DataLoader forks and across torchrun ranks.
        with h5py.File(episode.hdf5, "r") as handle:
            for camera in self.cameras:
                group = handle[f"observation/{camera}"]
                keys = ("rgb", "ccm", "ccm_valid")
                if any(group[key].shape[0] != episode.frames for key in keys):
                    raise ValueError(f"Index/HDF5 frame mismatch: {episode.hdf5}/{camera}")
                rgb_frames = []
                for i in indices:
                    # Training and evaluation both use the channel order returned by OpenCV.
                    raw = np.frombuffer(group["rgb"][i], dtype=np.uint8)
                    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Invalid JPEG: {episode.hdf5}/{camera}/{i}")
                    rgb_frames.append(image)
                rgbs.append(rgb_frames)
                ccm_frames = [
                    ccm_to_model_pixels(group["ccm"][i], group["ccm_valid"][i]) for i in indices
                ]
                if any(rgb.shape != ccm.shape for rgb, ccm in zip(rgb_frames, ccm_frames)):
                    raise ValueError(f"RGB/CCM shape mismatch: {episode.hdf5}/{camera}")
                ccms.append(ccm_frames)
        prompt = self.sample_prompt(ep_index)
        sample = dict(
            video=self._mosaic(rgbs),
            video_mask=torch.from_numpy(video_mask.copy()),
            prompt=prompt,
            task_index=self.prompt_to_task_index[prompt],
        )
        sample["ccm_video"] = self._mosaic(ccms)
        return sample
