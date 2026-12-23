"""Frame validity and masked Wan latent supervision for joint RGB and CCM."""

import torch
import torch.nn.functional as F


def validate_video_mask(mask, batch_size, num_frames, device=None):
    """True means a real sampled frame; RGB and CCM share the same timeline."""
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError("video_mask must be a bool tensor [B,T], True for real frames")
    if tuple(mask.shape) != (batch_size, num_frames):
        raise ValueError(
            f"video_mask must have shape {(batch_size, num_frames)}, got {tuple(mask.shape)}"
        )
    return mask.to(device=device)


def video_mask_to_latent(mask, temporal_factor=4):
    """Official Wan convention: frame 0 alone, then ANY real frame keeps a group.

    A mixed real/padded temporal group is one indivisible supervised latent.
    Only entirely padded groups are excluded; this is not an attention mask.
    """
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("Expected bool video_mask [B,T]")
    if mask.shape[1] < 1 or (mask.shape[1] - 1) % temporal_factor:
        raise ValueError("Wan frame mask length must be 1 + k * temporal_factor")
    tail = mask[:, 1:].reshape(
        mask.shape[0], (mask.shape[1] - 1) // temporal_factor, temporal_factor
    )
    return torch.cat([mask[:, :1], tail.any(dim=-1)], dim=1)


def masked_video_mse(pred, target, latent_mask=None):
    """Per-sample mean over real latent steps; empty targets yield grad-safe zero."""
    error = F.mse_loss(pred.float(), target.float(), reduction="none")
    if latent_mask is None:
        return error.mean(dim=(1, 2, 3, 4))
    if latent_mask.dtype != torch.bool or tuple(latent_mask.shape) != (
        pred.shape[0],
        pred.shape[2],
    ):
        raise ValueError("Latent validity mask does not match prediction [B,T]")
    per_frame = error.mean(dim=(1, 3, 4))
    valid = latent_mask.to(device=error.device)
    return per_frame.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
