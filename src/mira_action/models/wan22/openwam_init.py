"""Build the RGB/CCM model with frozen video and text components."""

from pathlib import Path
import logging
import torch
from safetensors import safe_open
from omegaconf import DictConfig, OmegaConf
from .wan22 import Wan22Core
from .wan_video_dit import WanVideoDiT
from .wan_video_vae import WanVideoVAE38
from .wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer

LOG = logging.getLogger(__name__)


def load_component(module, handle, prefix, allowed_missing=()):
    """Reject missing/unexpected tensors and shape mismatches before copying."""
    source = {k[len(prefix) :]: k for k in handle.keys() if k.startswith(prefix)}
    target = module.state_dict()
    missing = set(target) - set(source)
    unexpected = set(source) - set(target)
    if missing - set(allowed_missing) or unexpected or not source:
        raise ValueError(f"{prefix}: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for key, full in source.items():
        if tuple(handle.get_slice(full).get_shape()) != tuple(target[key].shape):
            raise ValueError(f"{full}: checkpoint/model shape mismatch")
    with torch.no_grad():
        for key, full in source.items():
            target[key].copy_(handle.get_tensor(full))
    return dict(loaded_tensors=len(source), new_parameters=sorted(missing), prefix=prefix)


def create_openwam_wan22_model(
    checkpoint_path,
    tokenizer_path,
    dit_config,
    tokenizer_max_len=128,
    train_shift=5.0,
    infer_shift=5.0,
    num_train_timesteps=1000,
    model_dtype=torch.bfloat16,
    device="cuda",
):
    if isinstance(dit_config, DictConfig):
        dit_config = OmegaConf.to_container(dit_config, resolve=True)
    checkpoint = Path(checkpoint_path).resolve()
    if not Path(tokenizer_path).is_dir():
        raise FileNotFoundError(tokenizer_path)
    reports = {}
    paths = {"tokenizer": str(tokenizer_path)}
    combined = checkpoint.is_file()

    def load(name, module, allowed_missing=()):
        path = checkpoint if combined else checkpoint / f"{name}.safetensors"
        prefix = f"video_backbone.{name}." if combined else ""
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            reports[name] = load_component(module, handle, prefix, allowed_missing)
        paths[name] = str(path) + (f"::video_backbone.{name}" if combined else "")

    dit = WanVideoDiT(**dit_config).to(device=device, dtype=model_dtype)
    if combined:
        load("dit", dit, ("modality_embedding.weight",))
    text_encoder = WanTextEncoder().to(device=device, dtype=model_dtype)
    load("text_encoder", text_encoder)
    vae = WanVideoVAE38().to(device=device, dtype=model_dtype)
    load("vae", vae)
    tokenizer = HuggingfaceTokenizer(str(tokenizer_path), seq_len=int(tokenizer_max_len))
    model = Wan22Core(
        dit,
        vae,
        text_encoder,
        tokenizer,
        device=device,
        torch_dtype=model_dtype,
        train_shift=float(train_shift),
        infer_shift=float(infer_shift),
        num_train_timesteps=int(num_train_timesteps),
    )
    model.model_paths = paths
    model.pretrained_load_report = dict(checkpoint=str(checkpoint), components=reports)
    LOG.info("Loaded video and text components: %s", reports)
    return model
