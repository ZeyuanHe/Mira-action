import json
import os
import re
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from omegaconf import DictConfig
from PIL import Image, ImageDraw
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim
from .utils.temporal_mask import validate_video_mask

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.fsdp_enabled = bool(cfg.get("fsdp", False))
        from .utils.fsdp import make_fsdp_plugin

        fsdp_plugin = make_fsdp_plugin(model, cfg) if self.fsdp_enabled else None
        backend = cfg.get("distributed_backend")
        if backend is None and torch.distributed.is_initialized():
            backend = torch.distributed.get_backend()
        handlers = [InitProcessGroupKwargs(backend=str(backend))] if backend else []
        self.accelerator = Accelerator(
            kwargs_handlers=handlers,
            fsdp_plugin=fsdp_plugin,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        logger.info(
            "Accelerate training: distributed_type=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        # Keep checkpoint status collectives off the FSDP/NCCL data plane.
        # NCCL object collectives can deserialize unrelated bytes if a failed
        # state-save path leaves ranks in different collective sequences.
        self._checkpoint_control_group = None
        if torch.distributed.is_initialized():
            from datetime import timedelta

            self._checkpoint_control_group = torch.distributed.new_group(
                backend="gloo", timeout=timedelta(minutes=5)
            )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        self._apply_dit_only_train_mode(self.model)
        trainable_params = list(self.model.dit.parameters())
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        self.steps_per_epoch = ceil(
            ceil(len(self.train_dataset) / (self.batch_size * self.accelerator.num_processes))
            / self.gradient_accumulation_steps
        )
        if cfg.get("checkpoint_every_epoch", False):
            self.save_every = self.steps_per_epoch
        if cfg.get("eval_every_epoch", False):
            self.eval_every = self.steps_per_epoch
        scheduler_steps = total_train_steps
        warmup_steps = int(scheduler_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=scheduler_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        weights_resume_step = cfg.get("weights_resume_step", None)
        if weights_resume_step is not None:
            if not self.fsdp_enabled or not self.resume or not Path(str(self.resume)).is_file():
                raise ValueError("weights_resume_step requires an explicit FSDP weight checkpoint")
        if self.fsdp_enabled:
            if self.resume and Path(str(self.resume)).is_file():
                payload = self.model.load_checkpoint(str(self.resume), optimizer=None)
                if self.accelerator.is_main_process:
                    logger.info(
                        "Loaded DiT weights from %s (source step %s)",
                        self.resume,
                        payload.get("step"),
                    )
                if weights_resume_step is not None and int(payload["step"]) != int(
                    weights_resume_step
                ):
                    raise ValueError("Weight checkpoint step does not match weights_resume_step")
                del payload
                self.resume = None  # Weight-only initialization occurs before sharding.
            self.model.dit, self.optimizer, self.train_loader, self.scheduler = (
                self.accelerator.prepare(
                    self.model.dit, self.optimizer, self.train_loader, self.scheduler
                )
            )
            self.distributed_train_model = self.model.dit
        else:
            self.model, self.optimizer, self.train_loader, self.scheduler = (
                self.accelerator.prepare(
                    self.model, self.optimizer, self.train_loader, self.scheduler
                )
            )
            self.distributed_train_model = self.model
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        if weights_resume_step is not None:
            self._restore_weights_only_progress(int(weights_resume_step))

        val_size = (
            len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        )
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _restore_weights_only_progress(self, step):
        if step <= 0 or step >= self.max_steps or step % self.steps_per_epoch:
            raise ValueError("Weight-only continuation must start at a completed epoch boundary")
        self.global_step = step
        self.epoch = step // self.steps_per_epoch
        self.batch_in_epoch = 0
        self.train_sampler.set_epoch_offset(self.epoch)
        self.train_sampler.clear_resume_batch_offset()
        # Advance only the LR schedule, never fabricate Adam moments/updates.
        import warnings

        scheduler = getattr(self.scheduler, "scheduler", self.scheduler)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(step):
                scheduler.step()
        logger.warning(
            "Weight-only continuation: step=%d epoch=%d lr=%.9g; Adam moments and RNG are fresh.",
            self.global_step,
            self.epoch,
            self.optimizer.param_groups[0]["lr"],
        )

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.get("workspace"),
            project=self.cfg.wandb.get("project", "mira-action"),
            name=self.cfg.wandb.get("name"),
            group=self.cfg.wandb.get("group"),
            mode=self.cfg.wandb.get("mode", "online"),
            dir=self.output_dir,
            config={
                name: self.cfg[name]
                for name in (
                    "num_epochs",
                    "batch_size",
                    "learning_rate",
                    "lr_scheduler_type",
                    "seed",
                    "gradient_accumulation_steps",
                    "mixed_precision",
                    "weight_decay",
                    "fsdp",
                )
            },
        )
        # Train and validation can log separately at the same optimizer step.
        # Use an explicit x axis instead of W&B's monotonically increasing row step.
        self.wandb_run.define_metric("global_step")
        self.wandb_run.define_metric("train/*", step_metric="global_step")
        self.wandb_run.define_metric("eval/*", step_metric="global_step")
        self.wandb_run.define_metric("performance/*", step_metric="global_step")
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.get("workspace"),
            self.cfg.wandb.get("project", "mira-action"),
            self.cfg.wandb.get("name"),
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log({**payload, "global_step": self.global_step})

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(
                f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:"
            )
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning(
            "Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2."
        )

    def _set_dit_only_train_mode(self):
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(
                f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}"
            )
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(
                f"`sample['video']` must have at least 2 frames for evaluation, got {num_video_frames}"
            )

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(
                f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}"
            )

        ccm = sample["ccm_video"]
        if ccm.ndim == 4:
            ccm = ccm.unsqueeze(0)
        if ccm.shape != video.shape:
            raise ValueError("Evaluation RGB/CCM shapes must match")
        video_mask = sample.get("video_mask")
        if isinstance(video_mask, torch.Tensor) and video_mask.ndim == 1:
            video_mask = video_mask.unsqueeze(0)
        video_mask = validate_video_mask(video_mask, video.shape[0], num_video_frames)

        return {
            "video": video,
            "video_mask": video_mask,
            "ccm_video": ccm,
            "prompt": prompt,
        }

    @torch.no_grad()
    def _evaluate_rgb_ccm(self, model, sample, eval_index):
        """Score both streams on valid future frames."""
        condition = {
            "input_image": sample["video"][0, :, 0],
            "input_ccm": sample["ccm_video"][0, :, 0],
        }
        streams = (("rgb", "video"), ("ccm", "ccm_video"))
        score_start = 1
        frame_mask = validate_video_mask(
            sample.get("video_mask"), sample["video"].shape[0], sample["video"].shape[2]
        )
        if frame_mask is None:
            frame_mask = torch.ones(
                (sample["video"].shape[0], sample["video"].shape[2]), dtype=torch.bool
            )
        score_mask = frame_mask[0].detach().cpu().clone()
        score_mask[:score_start] = False
        scored_frames = int(score_mask.sum())
        with self.accelerator.autocast():
            loss, losses = model.training_loss(sample)
            generated = model.infer(
                prompt=sample["prompt"][0],
                **condition,
                num_frames=sample["video"].shape[2],
                text_cfg_scale=1.0,
                num_inference_steps=self.eval_num_inference_steps,
                seed=42,
            )
        metrics = {"val_loss": float(loss)}
        for name, _ in streams:
            metrics[f"loss_{name}"] = losses[f"loss_{name}"]
        rows = []
        for name, key in streams:
            gt = sample[key][0]
            target = ((gt.float().cpu() + 1) / 2).clamp(0, 1)
            pred = pil_frames_to_video_tensor(generated[key])
            with self.accelerator.autocast():
                latent = model._encode_video_latents(
                    gt.unsqueeze(0).to(model.device, model.torch_dtype)
                )
                recon = pil_frames_to_video_tensor(model._decode_latents(latent))
            assert pred.shape == target.shape == recon.shape
            for suffix, p, t in (("rg", pred, target), ("rd", pred, recon), ("dg", recon, target)):
                # Backward predicts every CCM frame; joint/forward exclude their observed first frame.
                metrics[f"{name}_psnr_{suffix}"] = (
                    video_psnr(p[:, score_mask], t[:, score_mask])
                    if scored_frames
                    else float("nan")
                )
                metrics[f"{name}_ssim_{suffix}"] = (
                    video_ssim(p[:, score_mask], t[:, score_mask])
                    if scored_frames
                    else float("nan")
                )
            metrics[f"{name}_mse"] = (
                float((pred[:, score_mask] - target[:, score_mask]).square().mean())
                if scored_frames
                else float("nan")
            )
            rows.append(torch.cat([target, pred, recon], dim=-1))
        frames = []
        height, width = sample["video"].shape[-2:]
        for i in range(rows[0].shape[1]):
            canvas = Image.new("RGB", (3 * width, len(streams) * (height + 24)), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for row, (name, _) in enumerate(streams):
                y = row * (height + 24)
                array = (rows[row][:, i].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(
                    np.uint8
                )
                canvas.paste(Image.fromarray(array), (0, y + 24))
                for col, label in enumerate(("GT", "Prediction", "VAE reconstruction")):
                    padding_note = " | PAD: not scored" if not bool(frame_mask[0, i]) else ""
                    draw.text(
                        (col * width + 6, y + 5),
                        f"{name.upper()} | {label}{padding_note}",
                        fill="white",
                    )
            frames.append(canvas)
        stem = (
            Path(self.eval_dir)
            / f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}"
        )
        ep_index, _ = self.val_dataset.windows[eval_index]
        fps = self.val_dataset.episodes[ep_index].fps / self.val_dataset.frame_stride
        errors = []
        try:
            save_mp4(frames, str(stem.with_suffix(".mp4")), fps=fps)
            for name, key in streams:
                save_mp4(generated[key], str(stem) + f"_{name}.mp4", fps=fps)
            stem.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        metrics={k: (None if np.isnan(v) else v) for k, v in metrics.items()},
                        eval_index=eval_index,
                        predicted_frames_scored=scored_frames,
                        video_mask=frame_mask[0].cpu().tolist(),
                        prediction_metrics_valid=bool(scored_frames),
                        scored_frame_start=score_start,
                        ccm_mode=model.ccm_mode,
                        layout="rows: RGB/CCM, columns: GT/prediction/VAE reconstruction",
                        fps=fps,
                    ),
                    indent=2,
                )
                + "\n"
            )
        except Exception as exc:
            errors.append(f"RGB/CCM validation output {stem}: {exc!r}")
        self._checkpoint_errors(errors)
        keys = list(metrics)
        values = torch.tensor([metrics[k] for k in keys], device=self.accelerator.device).unsqueeze(
            0
        )
        # Tail windows containing only the observed frame have no valid prediction metric.
        means = self.accelerator.gather_for_metrics(values).nanmean(dim=0).tolist()
        result = dict(zip(keys, means))
        primary = "rgb"
        for suffix in ("rg", "rd", "dg"):
            for metric in ("psnr", "ssim"):
                result[f"{metric}_{suffix}"] = result[f"{primary}_{metric}_{suffix}"]
        result["video_path"] = str(stem.with_suffix(".mp4"))
        return result

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        rng = torch.Generator(device="cpu").manual_seed(
            self.global_step + self.accelerator.process_index
        )
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])
        try:
            return self._evaluate_rgb_ccm(model, sample, eval_index)
        finally:
            if was_dit_training:
                self._set_dit_only_train_mode()

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        if self.fsdp_enabled:
            # All ranks participate; only rank 0 obtains the full CPU DiT state.
            state = self.accelerator.get_state_dict(model.dit)
            if self.accelerator.is_main_process:
                from .utils.checkpoint_io import atomic_torch_save

                atomic_torch_save(
                    {"dit": state, "step": self.global_step, "torch_dtype": str(model.torch_dtype)},
                    ckpt_path,
                )
        else:
            model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def _save_weights_only_checkpoint(self, step_tag):
        from .utils.fsdp import atomic_json_save

        path = Path(self.weights_dir) / f"{step_tag}.pt"
        manifest = path.with_suffix(".pt.json")
        already_saved, errors = False, []
        if self.accelerator.is_main_process:
            try:
                if manifest.exists():
                    metadata = json.loads(manifest.read_text())
                    already_saved = (
                        path.is_file()
                        and metadata["global_step"] == self.global_step
                        and metadata["bytes"] == path.stat().st_size
                    )
                    if not already_saved:
                        raise ValueError(f"Invalid published weight manifest: {manifest}")
                elif path.exists():
                    raise FileExistsError(f"Refusing to overwrite unmanifested weights: {path}")
            except Exception as exc:
                errors.append(repr(exc))
        self._checkpoint_errors(errors)
        if torch.distributed.is_initialized():
            flag = torch.tensor([int(already_saved)], dtype=torch.int64)
            torch.distributed.broadcast(flag, src=0, group=self._checkpoint_control_group)
            already_saved = bool(flag.item())
        if already_saved:
            return {"weights_path": str(path), "state_path": None}
        errors = []
        if self.fsdp_enabled or self.accelerator.is_main_process:
            try:
                self._save_weights_checkpoint(step_tag)
            except Exception as exc:
                errors.append(repr(exc))
        self._checkpoint_errors(errors)
        errors = []
        if self.accelerator.is_main_process:
            try:
                atomic_json_save(
                    {
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "batch_in_epoch": self.batch_in_epoch,
                        "bytes": path.stat().st_size,
                        "checkpoint_type": "weights_only",
                        "optimizer_state_saved": False,
                        "saved_at": time.time(),
                    },
                    manifest,
                )
            except Exception as exc:
                errors.append(repr(exc))
        self._checkpoint_errors(errors)
        return {"weights_path": str(path), "state_path": None}

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"
        intermediate_weights_only = (
            self.cfg.get("checkpoint_state_final_only", False) and self.global_step < self.max_steps
        )
        if self.cfg.get("checkpoint_weights_only", False) or intermediate_weights_only:
            return self._save_weights_only_checkpoint(step_tag)
        state_path = Path(self.state_dir) / step_tag
        # Shared-filesystem metadata may become visible at different times on
        # different nodes. Every rank MUST take the same collective branch.
        already_saved = bool(
            self.accelerator.is_main_process and (state_path / "trainer_state.json").is_file()
        )
        if torch.distributed.is_initialized():
            saved_flag = torch.tensor(
                [int(already_saved)], dtype=torch.int64, device=self.accelerator.device
            )
            torch.distributed.broadcast(saved_flag, src=0)
            already_saved = bool(saved_flag.item())
        if already_saved:
            # The final step may also be a periodic checkpoint step.
            return {
                "weights_path": str(Path(self.weights_dir) / f"{step_tag}.pt"),
                "state_path": str(state_path),
            }
        staging = state_path.with_name(step_tag + ".incomplete")
        self._checkpoint_errors(
            [f"Checkpoint path already exists: {p}" for p in (state_path, staging) if p.exists()]
        )
        ckpt_path = None
        errors = []
        if self.fsdp_enabled or self.accelerator.is_main_process:
            try:
                ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
                if self.accelerator.is_main_process:
                    staging.mkdir()
            except Exception as exc:
                errors.append(repr(exc))
        self._checkpoint_errors(errors)
        errors = []
        try:
            self.accelerator.save_state(output_dir=str(staging))
        except Exception as exc:
            errors.append(repr(exc))
        self._checkpoint_errors(errors)
        errors = []
        if self.accelerator.is_main_process:
            try:
                self._save_trainer_state(str(staging))
                staging.rename(state_path)
            except Exception as exc:
                errors.append(repr(exc))
        self._checkpoint_errors(errors)
        return {"weights_path": ckpt_path, "state_path": str(state_path)}

    def _checkpoint_errors(self, local_errors):
        errors = [local_errors]
        if torch.distributed.is_initialized():
            errors = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(
                errors, local_errors, group=self._checkpoint_control_group
            )
        failures = [f"rank {rank}: {error}" for rank, items in enumerate(errors) for error in items]
        if failures:
            raise RuntimeError("Checkpoint was not published; " + "; ".join(failures))

    def load_training_state(self, state_dir: str):
        if str(state_dir).rstrip("/").endswith(".incomplete"):
            raise ValueError(f"Refusing incomplete checkpoint: {state_dir}")
        if self.fsdp_enabled:
            # Accelerate 1.12's FSDP1 loader seeds DCP with an empty optimizer
            # state, which silently omits Adam moments in a fresh process.
            optimizers = self.accelerator._optimizers
            self.accelerator._optimizers = []
            try:
                self.accelerator.load_state(input_dir=state_dir)
            finally:
                self.accelerator._optimizers = optimizers
            from .utils.fsdp import restore_sharded_optimizer

            restore_sharded_optimizer(self.model.dit, self.optimizer, state_dir)
        else:
            self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info(
            "Loaded accelerate training state from %s at step=%d", state_dir, self.global_step
        )
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        if self.max_steps is None:
            raise ValueError(
                "`max_steps` must be set before entering the while-step training loop."
            )

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.distributed_train_model):
                with self.accelerator.autocast():
                    loss, loss_dict = self.model(sample)
                finite_loss = self.accelerator.gather(torch.isfinite(loss.detach()).reshape(1))
                if not finite_loss.all().item():
                    raise FloatingPointError(
                        f"Non-finite training loss before optimizer step {self.global_step + 1}; "
                        f"finite loss by rank: {finite_loss.tolist()}"
                    )
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.distributed_train_model.parameters(), self.max_grad_norm
                    )
                    if self.fsdp_enabled and not torch.isfinite(grad_norm).all().item():
                        raise FloatingPointError(
                            "Non-finite FSDP gradient norm; no optimizer update performed"
                        )
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(
                            float(value), device=loss.device, dtype=torch.float32
                        ).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    grad_norm_tensor = torch.tensor(
                        grad_norm, device=loss.device, dtype=torch.float32
                    )
                    global_grad_norm = float(
                        self.accelerator.gather(grad_norm_tensor).mean().item()
                    )
                    if not np.isfinite(global_grad_norm):
                        raise FloatingPointError(
                            f"Non-finite gradient norm at optimizer step {self.global_step}: "
                            f"{global_grad_norm}; aborting without saving a checkpoint"
                        )

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    peak_gib = None
                    if (
                        self.fsdp_enabled
                        and self.log_every > 0
                        and self.global_step % self.log_every == 0
                    ):
                        peak = torch.tensor(
                            [torch.cuda.max_memory_allocated(self.accelerator.device) / 2**30],
                            device=self.accelerator.device,
                        )
                        peak_gib = float(self.accelerator.gather(peak).max().item())
                    if (
                        self.log_every > 0
                        and self.global_step % self.log_every == 0
                        and self.accelerator.is_main_process
                    ):
                        eta_str, steps_per_sec = self._estimate_eta()
                        if self.fsdp_enabled:
                            from .utils.fsdp import atomic_json_save

                            atomic_json_save(
                                {
                                    "status": "training",
                                    "global_step": self.global_step,
                                    "max_steps": self.max_steps,
                                    "loss": global_loss,
                                    "world_size": self.accelerator.num_processes,
                                    "batch_size_per_gpu": self.batch_size,
                                    "peak_allocated_gib": peak_gib,
                                    "steps_per_sec": steps_per_sec,
                                    "updated_at": time.time(),
                                },
                                Path(self.output_dir) / "training_status.json",
                            )
                        description = "[train] epoch=%d step=%d/%d loss=%.4f grad_norm=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                            global_grad_norm,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join(
                                [f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())]
                            )
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec
                            * self.batch_size
                            * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    # Publish the final state before validation output I/O.
                    # A failed video/JSON write must not lose completed training.
                    if self.global_step >= self.max_steps or (
                        self.fsdp_enabled
                        and self.save_every > 0
                        and self.global_step % self.save_every == 0
                    ):
                        self.save_checkpoint()

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        if self.fsdp_enabled:
                            from .utils.fsdp import preserve_validation_rng

                            with preserve_validation_rng(self.accelerator.device):
                                metrics = self.evaluate()
                        else:
                            metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = (
                                "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f"
                                % (
                                    self.global_step,
                                    metrics["val_loss"],
                                    metrics["psnr_rd"],
                                    metrics["ssim_rd"],
                                )
                            )
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            for key, value in metrics.items():
                                if key.startswith(("rgb_", "ccm_", "loss_rgb", "loss_ccm")):
                                    eval_payload[f"eval/{key}"] = float(value)
                            if "ccm_mse" in metrics:
                                logger.info(
                                    "[eval RGB/CCM] %s",
                                    {k: v for k, v in metrics.items() if k != "video_path"},
                                )
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
