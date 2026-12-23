"""DreamGen-style CCM inverse dynamics: SigLIP2 + visual mixer + flow DiT.

Independent PyTorch adaptation of NVIDIA/GR00T-Dreams (Apache-2.0).
References: IDM_dump/base.yaml and gr00t/model/action_head/{flow_matching_action_head_idm,
cross_attention_dit,multimodal_projector}.py. Not checkpoint-compatible.
"""

from dataclasses import dataclass
import math
import torch
from torch import nn

ARCHITECTURE = "ccm_dreamgen_flow_v1"


@dataclass
class CCMIDMConfig:
    input_modality: str = "ccm"
    num_frames: int = 9
    action_horizon: int | None = None
    num_views: int = 3
    action_dim: int = 14
    vision_encoder: str = "siglip2"
    vision_attention: str = "sdpa"
    vision_config: dict | None = None
    hidden_dim: int = 1024
    num_visual_layers: int = 4
    num_dit_layers: int = 8
    num_heads: int = 16
    dropout: float = 0.2
    num_inference_steps: int = 16
    vision_chunk_size: int = 0


def sinusoidal(t, dim):
    frequencies = torch.exp(
        torch.arange(0, dim, 2, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    phase = t.float()[..., None] * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class SpatialMerge(nn.Module):
    """2x2 concatenation followed by MLP; retain spatial structure."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(4 * dim), nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(self, x):
        b, h, w, d = x.shape
        if h % 2 or w % 2:
            raise ValueError("Patch grid must be divisible by four")
        x = x.reshape(b, h // 2, 2, w // 2, 2, d).permute(0, 1, 3, 2, 4, 5)
        return self.net(x.reshape(b, h // 2, w // 2, 4 * d))


class AttentionBlock(nn.Module):
    """DreamGen-style pre-norm attention + GELU FFN; optional flow AdaNorm."""

    def __init__(self, dim, heads, dropout, adaptive=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not adaptive)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim)) if adaptive else None
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, bias=True, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, temb=None):
        q = self.norm1(x)
        if self.modulation is not None:
            scale, shift = self.modulation(temb).chunk(2, -1)
            q = q * (1 + scale[:, None]) + shift[:, None]
        kv = q if context is None else context
        x = x + self.dropout(self.attention(q, kv, kv, need_weights=False)[0])
        return x + self.ff(self.norm2(x))


class CCMActionIDM(nn.Module):
    """Decode CCM frames into absolute joint and gripper targets by flow integration."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        c = self.config
        self.action_horizon = c.num_frames if c.action_horizon is None else c.action_horizon
        if c.input_modality != "ccm" or c.vision_encoder != "siglip2":
            raise ValueError("Expected a SigLIP2 CCM decoder")
        if self.action_horizon != c.num_frames:
            raise ValueError("Expected one action per CCM frame")
        for name in (
            "num_frames",
            "num_views",
            "action_dim",
            "hidden_dim",
            "num_visual_layers",
            "num_dit_layers",
            "num_heads",
            "num_inference_steps",
        ):
            if not isinstance(getattr(c, name), int) or getattr(c, name) <= 0:
                raise ValueError(name + " must be a positive integer")
        if not isinstance(c.vision_chunk_size, int) or c.vision_chunk_size < 0:
            raise ValueError("vision_chunk_size must be nonnegative; 0 means full batch")
        if c.hidden_dim % c.num_heads or c.hidden_dim % 4 or c.num_dit_layers < 2:
            raise ValueError("hidden_dim divisible by heads and 4; at least two DiT layers")
        if not 0 <= c.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if c.vision_attention not in ("sdpa", "eager"):
            raise ValueError("vision_attention must be sdpa or eager")
        from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
        from transformers.models.siglip.modeling_siglip import SiglipVisionModel

        if c.vision_config is None:
            raise ValueError("The decoder checkpoint must include the SigLIP2 configuration")
        vc = SiglipVisionConfig(**c.vision_config)
        vc._attn_implementation = c.vision_attention
        self.vision = SiglipVisionModel(vc)
        c.vision_config = self.vision.config.to_dict()
        vc = self.vision.config
        if vc.image_size % (4 * vc.patch_size):
            raise ValueError("SigLIP image size must be divisible by 4*patch_size")
        self.grid = vc.image_size // vc.patch_size // 4
        # Only patch tokens are used, not SigLIP's attention-pooling head.
        self.vision.vision_model.head.requires_grad_(False)
        self.vision.vision_model.use_head = False
        d = c.hidden_dim
        self.vision_project = nn.Linear(vc.hidden_size, d)
        self.spatial_merge = nn.Sequential(SpatialMerge(d), SpatialMerge(d))
        self.view_embedding = nn.Parameter(torch.randn(c.num_views, d) * 0.02)
        self.spatial_embedding = nn.Parameter(torch.randn(self.grid**2, d) * 0.02)
        self.visual_mixer = nn.ModuleList(
            [AttentionBlock(d, c.num_heads, c.dropout) for _ in range(c.num_visual_layers)]
        )
        self.action_project = nn.Linear(c.action_dim, d)
        self.action_time_fusion = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.flow_time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.dit = nn.ModuleList(
            [
                AttentionBlock(d, c.num_heads, c.dropout, adaptive=True)
                for _ in range(c.num_dit_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.output_project = nn.Linear(d, d)
        self.action_decoder = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, c.action_dim))
        self.register_buffer("action_mean", torch.zeros(c.action_dim))
        self.register_buffer("action_std", torch.ones(c.action_dim))

    def _timestamps(self, timestamps, batch, device):
        if timestamps is None or timestamps.shape != (batch, self.config.num_frames):
            raise ValueError("Explicit timestamps [B,K] in seconds are required")
        timestamps = timestamps.to(device=device, dtype=torch.float32)
        if not torch.isfinite(timestamps).all() or (timestamps[:, 1:] < timestamps[:, :-1]).any():
            raise ValueError("timestamps must be finite and nondecreasing")
        return timestamps - timestamps[:, :1]

    def encode_ccm(self, ccm, timestamps):
        c = self.config
        size = self.vision.config.image_size
        if ccm.ndim != 6 or tuple(ccm.shape[1:]) != (c.num_frames, c.num_views, 3, size, size):
            raise ValueError("expected [B,K,V,3,S,S] matching encoder/model config")
        if not ccm.is_floating_point() or not torch.isfinite(ccm).all():
            raise ValueError("CCM must be finite floating-point model pixels")
        if ccm.min() < -1.001 or ccm.max() > 1.001:
            raise ValueError("CCM model pixels must be in [-1,1]")
        b, k, v = ccm.shape[:3]
        t = self._timestamps(timestamps, b, ccm.device)
        images = ccm.reshape(b * k * v, 3, size, size)
        features = []
        for chunk in images.split(c.vision_chunk_size or len(images)):
            f = self.vision.vision_model(chunk, return_dict=True).last_hidden_state
            side = size // self.vision.config.patch_size
            f = self.vision_project(f).reshape(len(chunk), side, side, c.hidden_dim)
            features.append(self.spatial_merge(f).flatten(1, 2))
        x = torch.cat(features).reshape(b, k, v, self.grid**2, c.hidden_dim)
        pe = sinusoidal(t, c.hidden_dim).to(x.dtype)
        x = (
            x
            + pe[:, :, None, None]
            + self.view_embedding[None, None, :, None]
            + self.spatial_embedding[None, None, None]
        )
        x = x.reshape(b, k * v * self.grid**2, c.hidden_dim)
        for block in self.visual_mixer:
            x = block(x)
        return x

    def forward(self, noisy_actions, flow_time, context, timestamps):
        """Predict dA/dtau, NOT normalized actions. context comes from encode_ccm."""
        c = self.config
        b = context.shape[0]
        if noisy_actions.shape != (b, self.action_horizon, c.action_dim):
            raise ValueError("noisy_actions must be [B,K,A]")
        if (
            flow_time.shape != (b,)
            or not torch.isfinite(flow_time).all()
            or (flow_time < 0).any()
            or (flow_time > 1).any()
        ):
            raise ValueError("flow_time must be finite [B] within [0,1]")
        if not torch.isfinite(noisy_actions).all():
            raise ValueError("nonfinite noisy actions")
        visual_times = self._timestamps(timestamps, b, noisy_actions.device)
        times = visual_times
        tau = flow_time.float() * 1000
        a = self.action_project(noisy_actions)
        tau_emb = sinusoidal(tau, c.hidden_dim).to(a.dtype)
        a = self.action_time_fusion(
            torch.cat((a, tau_emb[:, None].expand(-1, self.action_horizon, -1)), -1)
        )
        a = a + sinusoidal(times, c.hidden_dim).to(a.dtype)
        temb = self.flow_time(sinusoidal(tau, 256).to(a.dtype))
        for i, block in enumerate(self.dit):
            condition = context if i % 2 == 0 else None
            a = block(a, condition, temb)
        scale, shift = self.output_modulation(temb).chunk(2, -1)
        a = self.output_norm(a) * (1 + scale[:, None]) + shift[:, None]
        return self.action_decoder(self.output_project(a))

    @torch.no_grad()
    def sample_normalized(
        self,
        ccm,
        timestamps,
        *,
        noise=None,
        num_steps=None,
        generator=None,
        context=None,
    ):
        if self.training:
            raise RuntimeError("Call model.eval() before sampling")
        steps = self.config.num_inference_steps if num_steps is None else num_steps
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("num_steps must be a positive integer")
        shape = (len(ccm), self.action_horizon, self.config.action_dim)
        a = (
            torch.randn(shape, device=ccm.device, dtype=torch.float32, generator=generator)
            if noise is None
            else noise.float().clone()
        )
        if a.shape != shape or not torch.isfinite(a).all():
            raise ValueError("invalid initial action noise")
        context = self.encode_ccm(ccm, timestamps) if context is None else context
        for i in range(steps):
            tau = torch.full((len(a),), i / steps, device=a.device, dtype=torch.float32)
            a = a + self(a, tau, context, timestamps).float() / steps
        if not torch.isfinite(a).all():
            raise FloatingPointError("Nonfinite sampled actions")
        return a

    @torch.no_grad()
    def predict(self, ccm, timestamps, **kwargs):
        return (
            self.sample_normalized(ccm, timestamps, **kwargs) * self.action_std + self.action_mean
        )


def load_idm_checkpoint(path, device="cpu"):
    """Trusted local checkpoints only. Restore without network or pretrained download."""
    # Historical trainer files include NumPy arrays in the RNG/statistics state.
    # Keep the weights-only unpickler and scope this allowlist to a trusted IDM.
    import numpy as np

    allowed = [np.dtype, np.ndarray, np.core.multiarray._reconstruct]
    allowed += [type(np.dtype(t)) for t in (np.float32, np.float64, np.uint32, np.int32, np.int64)]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a CCM IDM checkpoint")
    from dataclasses import fields

    # Read only fields used by the inference module in training checkpoints.
    options = payload["model_config"]
    config = CCMIDMConfig(
        **{f.name: options[f.name] for f in fields(CCMIDMConfig) if f.name in options}
    )
    model = CCMActionIDM(config)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), payload
