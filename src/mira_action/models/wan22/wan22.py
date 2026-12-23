import torch
from PIL import Image
from typing import Optional, Sequence, Union


from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .wan_video_dit import WanVideoDiT
from ...utils.temporal_mask import validate_video_mask, video_mask_to_latent, masked_video_mse


class Wan22Core(torch.nn.Module):
    """Joint RGB and CCM prediction with Wan2.2-TI2V-5B."""

    def __init__(
        self,
        dit: WanVideoDiT,
        vae,
        text_encoder,
        tokenizer,
        device="cpu",
        torch_dtype=torch.float32,
        train_shift: float = 5.0,
        infer_shift: float = 5.0,
        num_train_timesteps: int = 1000,
    ):
        super().__init__()
        self.dit = dit
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.train_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=train_shift,
        )
        self.infer_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=infer_shift,
        )
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.to(self.device)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.dit.to(*args, **kwargs)
        self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        return prompt_emb.to(device=self.device), mask

    def _encode_video_latents(
        self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        if tiled:
            raise NotImplementedError("Batched VAE encoding does not support tiled encoding.")
        return self.vae.model.encode(video_tensor.to(self.device), self.vae.scale)

    def _encode_input_image_latents_tensor(
        self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        if tiled:
            raise NotImplementedError("Batched VAE image encoding does not support tiled encoding.")
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        return self.vae.model.encode(image.unsqueeze(0), self.vae.scale)

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(
            latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def _model_fn(
        self,
        latents: torch.Tensor,  # [B, C, T, H, W]
        timestep: torch.Tensor,  # [B] or [1] (inference mode)
        context: torch.Tensor,  # [B, L, D]
        context_mask: Optional[torch.Tensor] = None,  # [B, L]
        fuse_vae_embedding_in_latents=False,
    ):
        return self.dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )

    ccm_mode = "ccm_joint"

    def build_inputs(self, sample, tiled=False):
        video = sample["video"]
        prompt = sample["prompt"]
        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"`sample['video']` must be a torch.Tensor with shape [B, 3, T, H, W], got {type(video)}"
            )
        if video.ndim != 5:
            raise ValueError(
                f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}"
            )
        if video.shape[1] != 3:
            raise ValueError(
                f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}"
            )

        if isinstance(prompt, str):
            prompt_list = [prompt]
        elif isinstance(prompt, Sequence):
            prompt_list = list(prompt)
        else:
            raise TypeError(f"`sample['prompt']` must be str or list[str], got {type(prompt)}")

        batch_size, _, num_frames, height, width = video.shape
        if len(prompt_list) != batch_size:
            raise ValueError(
                f"Prompt batch mismatch: got len(prompt)={len(prompt_list)} and video batch={batch_size}"
            )
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")

        video_mask = validate_video_mask(
            sample.get("video_mask"), batch_size, num_frames, self.device
        )
        latent_mask = video_mask_to_latent(video_mask) if video_mask is not None else None
        input_video = video.to(device=self.device, dtype=self.torch_dtype)
        input_latents = self._encode_video_latents(
            input_video, tiled=tiled
        )  # [B, C, Latent_T, H', W']
        ccm = sample["ccm_video"]
        if ccm.shape != video.shape:
            raise ValueError("RGB and CCM must have matching [B,3,T,H,W] shapes")
        ccm_latents = self._encode_video_latents(
            ccm.to(device=self.device, dtype=self.torch_dtype), tiled=tiled
        )
        input_latents = torch.cat([input_latents, ccm_latents], dim=1)
        # The observed node contains both modalities and is never a prediction target.
        first_frame_latents = input_latents[:, :, :1]
        context, context_mask = self.encode_prompt(prompt_list)
        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "latent_mask": latent_mask,
            "first_frame_latents": first_frame_latents,
        }

    def training_loss(self, sample, tiled=False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        latent_mask = inputs["latent_mask"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        # 1. Continuous timestep sampling and noise injection.
        noise = torch.randn_like(input_latents)
        timestep = self.train_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_scheduler.add_noise(input_latents, noise, timestep)
        target = self.train_scheduler.training_target(input_latents, noise, timestep)

        latents[:, :, 0:1] = inputs["first_frame_latents"][:, : latents.shape[1]]
        pred = self._model_fn(
            latents=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
        )
        pred = pred[:, :, 1:]
        target = target[:, :, 1:]
        if latent_mask is not None:
            latent_mask = latent_mask[:, 1:]
        loss_per_sample = masked_video_mse(pred, target, latent_mask)
        sample_weight = self.train_scheduler.training_weight(timestep).to(
            loss_per_sample.device, dtype=loss_per_sample.dtype
        )
        loss_total = (loss_per_sample * sample_weight).mean()
        loss_dict = {
            "loss_video": float(loss_total.detach().item()),
        }
        names = ("rgb", "ccm")
        for name, p, y in zip(names, pred.chunk(2, dim=1), target.chunk(2, dim=1)):
            per_sample = masked_video_mse(p, y, latent_mask)
            loss_dict[f"loss_{name}"] = float((per_sample * sample_weight).mean().detach())
        return loss_total, loss_dict

    @torch.no_grad()
    def infer(
        self,
        prompt: str,
        input_image: Optional[torch.Tensor] = None,
        num_frames: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        input_ccm: Optional[torch.Tensor] = None,
    ):
        """Generate aligned RGB and CCM clips from their first frames and text."""
        self.eval()
        if not isinstance(input_image, torch.Tensor) or num_frames is None:
            raise ValueError("RGB generation requires input_image and num_frames")
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if input_ccm is not None and input_ccm.ndim == 3:
            input_ccm = input_ccm.unsqueeze(0)
        if input_ccm is None or input_ccm.shape != input_image.shape:
            raise ValueError("RGB/CCM inference requires input_ccm matching input_image [1,3,H,W]")
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_frames:
            raise ValueError(f"`num_frames` must satisfy T % 4 == 1, got {num_frames}")

        latent_t = (num_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents = torch.randn(
            (1, self.vae.model.z_dim * 2, latent_t, latent_h, latent_w),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        z = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        ccm_z = self._encode_input_image_latents_tensor(
            input_ccm.to(device=self.device, dtype=self.torch_dtype), tiled=tiled
        )
        z = torch.cat([z, ccm_z], dim=1)
        latents[:, :, 0:1] = z
        first_frame_latents = z

        context_posi, context_posi_mask = self.encode_prompt(prompt)
        context_nega = None
        context_nega_mask = None
        if text_cfg_scale != 1.0:
            context_nega, context_nega_mask = self.encode_prompt(
                "" if negative_prompt is None else negative_prompt
            )

        infer_timesteps, infer_deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep = step_t.unsqueeze(0).to(dtype=latents.dtype, device=self.device)
            noise_pred_posi = self._model_fn(
                latents=latents,
                timestep=timestep,
                context=context_posi,
                context_mask=context_posi_mask,
                fuse_vae_embedding_in_latents=True,
            )
            noise_pred = noise_pred_posi
            if context_nega is not None:
                noise_pred_text_nega = self._model_fn(
                    latents=latents,
                    timestep=timestep,
                    context=context_nega,
                    context_mask=context_nega_mask,
                    fuse_vae_embedding_in_latents=True,
                )
                noise_pred = noise_pred + (text_cfg_scale - 1.0) * (
                    noise_pred_posi - noise_pred_text_nega
                )
            latents = self.infer_scheduler.step(noise_pred, step_delta, latents)
            latents[:, :, 0:1] = first_frame_latents

        rgb, ccm = latents.chunk(2, dim=1)
        return {
            "video": self._decode_latents(rgb, tiled=tiled),
            "ccm_video": self._decode_latents(ccm, tiled=tiled),
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        from mira_action.utils.checkpoint_io import atomic_torch_save

        payload = {
            "dit": self.dit.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        atomic_torch_save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.dit.load_state_dict(payload["dit"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
