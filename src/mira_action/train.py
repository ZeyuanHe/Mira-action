"""Fine-tune the joint RGB and CCM Wan policy with torchrun."""

import argparse
import os
import hashlib
import logging
from pathlib import Path

from .protocol import TASKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, help="Select one clean task instead of all eight")
    p.add_argument("--instructions", type=Path)
    p.add_argument("--assets", "--foundation", type=Path, help="VAE, text encoder and tokenizer directory")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--init", type=Path, help="Mira DiT .pt, loaded without optimizer state")
    p.add_argument("--output", type=Path)
    p.add_argument("--check-data", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if not a.check_data and (not a.output or not (a.init or a.assets)):
        p.error("training requires --init and --output")
    if min(a.epochs, a.batch_size) < 1 or a.workers < 0:
        p.error("Invalid training parameters")
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from mira_action.utils.pytorch_utils import set_global_seed
    from .model import settings
    from .protocol import write

    cfg = settings(a.assets or (a.init.parent if a.init else "."), a.tokenizer)
    if not a.check_data and not a.init and not Path(cfg.model.checkpoint_path).is_file():
        p.error("provide the pretrained DiT checkpoint with --init")
    cfg.batch_size = a.batch_size
    cfg.num_workers = a.workers
    cfg.num_epochs = a.epochs
    cfg.resume = str(a.init.resolve()) if a.init else None
    cfg.data.train.index_files.clean = str(a.index.resolve())
    if a.task:
        cfg.data.train.tasks = [a.task]
    if a.instructions:
        ds = cfg.data.train
        ds._target_ = "mira_action.datasets.robotwin_instruction_sidecar.InstructionSidecarRoboTwinRGBCCMDataset"
        ds.instruction_manifest = str(a.instructions.resolve())
        ds.instruction_manifest_sha256 = hashlib.sha256(a.instructions.read_bytes()).hexdigest()
    if a.check_data:
        data = instantiate(cfg.data.train)
        sample = data[-1]
        print(f"{len(data.episodes)} episodes, {len(data)} windows")
        print({k: list(v.shape) for k, v in sample.items() if torch.is_tensor(v)})
        print("Tail mask", sample["video_mask"].tolist())
        return
    from mira_action.trainer import Wan22Trainer

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]):
        cfg.fsdp_sharding_strategy = "FULL_SHARD"
    os.environ["ACCELERATE_USE_FSDP"] = "true"
    torch.backends.cuda.enable_cudnn_sdp(False)
    logging.basicConfig(level=logging.INFO if int(os.environ["RANK"]) == 0 else logging.WARNING)
    cfg.output_dir = str(a.output.resolve())
    dist.init_process_group("nccl")
    try:
        if dist.get_rank() == 0:
            a.output.mkdir(parents=True, exist_ok=False)
            OmegaConf.save(cfg, a.output / "config.yaml", resolve=True)
        dist.barrier()
        set_global_seed(cfg.seed)
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=f"cuda:{rank}")
        data = instantiate(cfg.data.train)
        if dist.get_rank() == 0:
            write(a.output / "dataset_inventory.json", data.inventory())
        Wan22Trainer(model, data, cfg=cfg).train()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
