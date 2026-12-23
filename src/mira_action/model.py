"""Joint video policy and optional neural inverse dynamics."""

from pathlib import Path
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from .protocol import RESOURCES, neural_seed, write
from mira_action.datasets.robotwin_indexed_ccm import IndexedRoboTwinRGBCCMDataset
from mira_action.models.ccm_idm import load_idm_checkpoint


def settings(foundation, tokenizer=None):
    cfg = OmegaConf.load(RESOURCES / "finetune.yaml")
    path = Path(foundation).resolve()
    folder = path.parent if path.is_file() else path
    legacy = folder / "checkpoint_step_154000.safetensors"
    if path.is_dir() and legacy.is_file() and not (folder / "vae.safetensors").is_file():
        path = legacy
    cfg.model.checkpoint_path = str(path)
    cfg.model.tokenizer_path = str(
        Path(tokenizer).resolve() if tokenizer else folder / "tokenizer/google/umt5-xxl"
    )
    return cfg


def resize_model_pixels(views, image_size=(128, 160)):
    """List of V [K,3,H,W] CCM model-pixel tensors in [-1,1]."""
    if not views or any(x.ndim != 4 or x.shape[1] != 3 for x in views):
        raise ValueError("Need nonempty list of [K,3,H,W] views")
    if len({x.shape[0] for x in views}) != 1:
        raise ValueError("View frame counts differ")
    return torch.stack(
        [
            F.interpolate(
                x.float(), size=image_size, mode="bilinear", align_corners=False, antialias=True
            )
            for x in views
        ],
        dim=1,
    )


@torch.inference_mode()
def predict_actions(model, mosaic, folder, case, cycle):
    case_id = f"{case['task']}_{case['seed']}"
    seed = neural_seed(case, cycle)
    assert mosaic.shape == (9, 384, 320, 3) and mosaic.dtype == np.uint8
    imgs = torch.from_numpy(mosaic).permute(0, 3, 1, 2).float() / 127.5 - 1
    views = resize_model_pixels(
        [imgs[:, :, :256], imgs[:, :, 256:, :160], imgs[:, :, 256:, 160:]], (256, 256)
    )[None].cuda()
    assert tuple(views.shape) == (1, 9, 3, 3, 256, 256)
    times = torch.arange(9, device="cuda")[None] * (4 / 15)
    start = time.monotonic()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.predict(views, times, generator=generator, num_steps=16)
    out = result[0].float().cpu().numpy()
    assert out.shape == (9, 14) and np.isfinite(out).all()
    np.save(folder / "idm.npy", out)
    write(
        folder / "idm_audit.json",
        dict(
            case=case_id,
            cycle=cycle,
            seconds=time.monotonic() - start,
            noise_seed=seed,
            source="Wan ccm_video",
            shape=list(out.shape),
        ),
    )


class Policy:
    def __init__(self, foundation, wan, tokenizer=None, decoder=None):
        cfg = settings(foundation, tokenizer)
        torch.backends.cuda.enable_cudnn_sdp(False)
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda:0")
        payload = torch.load(wan, map_location="cpu", mmap=True, weights_only=True)
        self.model.dit.load_state_dict(payload["dit"], strict=True)
        self.model.eval().requires_grad_(False)
        self.decoder = None
        if decoder:
            self.decoder, _ = load_idm_checkpoint(decoder, "cuda")
            if (
                self.decoder.config.input_modality != "ccm"
                or self.decoder.action_horizon != 9
                or self.decoder.config.action_dim != 14
            ):
                raise ValueError("Expected a 9-node CCM decoder for 14-D actions")

    def predict(self, folder, case, cycle):
        from .robotwin.video import predictions

        layout = object.__new__(IndexedRoboTwinRGBCCMDataset)
        layout.video_size = (384, 320)
        with np.load(folder / "observation.npz", allow_pickle=False) as z:
            rgb = z["rgb"]
            pm = z["ccm"]
            seed = int(z["seed"])
        assert rgb.shape == pm.shape == (3, 240, 320, 3) and rgb.dtype == pm.dtype == np.uint8
        tensors = [
            layout._mosaic([[x] for x in stream])[:, 0][None].to("cuda", torch.bfloat16)
            for stream in [rgb, pm]
        ]
        started = time.monotonic()
        with torch.inference_mode():
            pred = self.model.infer(
                prompt=case["instruction"],
                input_image=tensors[0],
                input_ccm=tensors[1],
                num_frames=9,
                num_inference_steps=10,
                text_cfg_scale=1.0,
                seed=seed,
            )
        torch.cuda.synchronize()
        arrays = {k: np.stack([np.asarray(im) for im in pred[k]]) for k in ["video", "ccm_video"]}
        assert all(v.shape == (9, 384, 320, 3) and v.dtype == np.uint8 for v in arrays.values())
        native = np.stack(
            [
                np.stack(
                    [
                        cv2.resize(frame[:256], (320, 240), interpolation=cv2.INTER_LINEAR),
                        cv2.resize(frame[256:, :160], (320, 240), interpolation=cv2.INTER_LINEAR),
                        cv2.resize(frame[256:, 160:], (320, 240), interpolation=cv2.INTER_LINEAR),
                    ]
                )
                for frame in arrays["ccm_video"]
            ]
        )
        native[0] = pm
        arrays.update(ccm_native=native, times=np.arange(9, dtype=float) * 4 / 15)
        np.savez_compressed(folder / "prediction.npz", **arrays)
        write(folder / "prediction.meta.json", dict(seconds=time.monotonic() - started, seed=seed))
        if self.decoder is not None:
            predict_actions(self.decoder, arrays["ccm_video"], folder, case, cycle)
        predictions(folder)
