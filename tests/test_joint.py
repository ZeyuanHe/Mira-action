"""CPU checks for the public policy configuration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mira_action.model import settings
from mira_action.models.wan22 import openwam_init
from mira_action.models.wan22.wan_video_dit import WanVideoDiT


class JointPolicy(unittest.TestCase):
    def setUp(self):
        options = dict(settings(".").model.dit_config)
        options.update(
            hidden_dim=48,
            in_dim=3,
            out_dim=3,
            num_layers=1,
            ffn_dim=64,
            text_dim=12,
            freq_dim=12,
            num_heads=2,
            attn_head_dim=24,
        )
        self.dit = WanVideoDiT(**options)

    def test_frozen_components(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tokenizer/google/umt5-xxl").mkdir(parents=True)
            weights = {}
            for name, value in (("text_encoder", 1.0), ("vae", 2.0), ("dit", 3.0)):
                tensor = torch.full((2, 2), value)
                weights[f"video_backbone.{name}.weight"] = tensor
                if name != "dit":
                    save_file({"weight": tensor}, folder / f"{name}.safetensors")
            combined = folder / "checkpoint_step_154000.safetensors"
            save_file(weights, combined)
            policy = folder / "pretrained.pt"
            torch.save({"dit": {"weight": torch.full((2, 2), 4.0)}}, policy)

            def linear():
                return torch.nn.Linear(2, 2, bias=False)

            with patch.multiple(
                openwam_init,
                WanVideoDiT=linear,
                WanTextEncoder=linear,
                WanVideoVAE38=linear,
                HuggingfaceTokenizer=lambda *args, **kwargs: None,
            ):
                for path in (folder, combined):
                    cfg = settings(path).model
                    model = openwam_init.create_openwam_wan22_model(
                        cfg.checkpoint_path, cfg.tokenizer_path, {}, device="cpu",
                        model_dtype=torch.float32,
                    )
                    self.assertEqual("dit" in model.model_paths, path == combined)
                    model.load_checkpoint(policy)
                    torch.testing.assert_close(model.dit.weight, torch.full((2, 2), 4.0))
                    torch.testing.assert_close(model.text_encoder.weight, torch.ones(2, 2))
                    torch.testing.assert_close(model.vae.weight, torch.full((2, 2), 2.0))

    def test_observed_grids(self):
        # Each modality has three latent frames of four tokens.
        mask = self.dit.build_video_to_video_mask(24, 4, torch.device("cpu"))
        expected = torch.ones(24, 24, dtype=torch.bool)
        expected[:4, 12:16] = False
        expected[12:16, :4] = False
        torch.testing.assert_close(mask, expected)

    def test_joint_denoising(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.randn(2, 6, 3, 4, 4)
            y = self.dit(x, torch.tensor([100.0, 500.0]), torch.randn(2, 3, 12))
            self.assertEqual(x.shape, y.shape)
            rgb, ccm = y.chunk(2, dim=1)
            (rgb[:, :, 1:].square().mean() + ccm[:, :, 1:].square().mean()).backward()
            grad = self.dit.modality_embedding.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.norm(dim=1) > 0).all())
