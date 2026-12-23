"""Explicit, identity-checked instruction sidecars for indexed RGB/CCM episodes."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import h5py

from .robotwin_indexed_ccm import IndexedRoboTwinRGBCCMDataset


def _read_verified(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Instruction content changed: {path}")
    return json.loads(raw)


class InstructionSidecarRoboTwinRGBCCMDataset(IndexedRoboTwinRGBCCMDataset):
    """Keep image sampling unchanged; sample one matching instruction per access."""

    def __init__(self, instruction_manifest, instruction_manifest_sha256, **kwargs):
        super().__init__(**kwargs)
        manifest_path = Path(instruction_manifest)
        manifest = _read_verified(manifest_path, instruction_manifest_sha256)
        if manifest.get("index_sha256") != self.index_sha256:
            raise ValueError("Instruction manifest belongs to a different dataset index")
        entries = manifest.get("episodes")
        if not isinstance(entries, list):
            raise ValueError("Instruction manifest must contain episode records")
        by_path = {}
        for entry in entries:
            path = entry["hdf5"]
            if path in by_path:
                raise ValueError(f"Duplicate instruction identity: {path}")
            by_path[path] = entry
        if set(by_path) != {str(ep.hdf5) for ep in self.episodes}:
            raise ValueError("Instruction manifest must cover exactly the selected episodes")
        prompts, updated = {}, []
        for ep in self.episodes:
            entry = by_path[str(ep.hdf5)]
            sidecar = (manifest_path.parent / entry["instruction_file"]).resolve()
            if not sidecar.is_relative_to(manifest_path.parent.resolve()):
                raise ValueError("Instruction file must stay inside the manifest directory")
            data = _read_verified(sidecar, entry["sha256"])
            with h5py.File(ep.hdf5, "r") as handle:
                metadata = json.loads(handle["metadata/json"][()])
            case = metadata["case"]
            identity = dict(
                task=ep.task,
                episode=ep.episode_id,
                seed=int(case["seed"]),
                hdf5=str(ep.hdf5),
                variant=ep.variant,
            )
            for label, record in (("manifest", entry), ("instruction", data)):
                if any(record.get(k) != value for k, value in identity.items()):
                    raise ValueError(f"{label} episode identity mismatch: {ep.hdf5}")
            if case["task"] != ep.task or int(case["episode"]) != ep.episode_id:
                raise ValueError(f"HDF5/index identity mismatch: {ep.hdf5}")
            pool = []
            for split in ("seen",) if ep.variant in ("clean", "real") else ("seen", "unseen"):
                options = data.get(split)
                if (
                    not isinstance(options, list)
                    or not options
                    or any(not isinstance(text, str) or not text.strip() for text in options)
                ):
                    raise ValueError(f"Invalid {split} instruction pool: {sidecar}")
                pool.extend(options)
            for prompt in pool:
                prompts.setdefault(prompt, len(prompts))
            updated.append(
                replace(ep, prompt_pool=tuple(pool), prompt=pool[0], task_index=prompts[pool[0]])
            )
        self.episodes = updated
        self.prompt_to_task_index = prompts
        self.tasks = {index: prompt for prompt, index in prompts.items()}
        self.instruction_manifest = str(manifest_path)
        self.instruction_manifest_sha256 = instruction_manifest_sha256

    def inventory(self):
        inventory = super().inventory()
        inventory["instruction_sampling"].update(
            source="identity-checked episode instruction sidecars",
            manifest=self.instruction_manifest,
            manifest_sha256=self.instruction_manifest_sha256,
        )
        return inventory
