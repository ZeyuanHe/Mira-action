# Mira Action

This is the official implementation of **Mira Action: Canonical Visual Action Maps for Robotic World Models**.

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-2612.36781-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2612.36781)
[![Project Page](https://img.shields.io/badge/Project-Page-007EC6?logo=googlechrome&logoColor=white)](https://vast-eden.ai/?p=mira-action)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFCA28?logo=huggingface)](https://huggingface.co/ZeyuanHE/Mira-Action)

</div>

## Environment

Follow these steps to set up the environment from the repository root.

```bash
bash tools/install.sh
export PYTHONPATH="$PWD/.mira_deps${PYTHONPATH:+:$PYTHONPATH}"
export ROBOTWIN_ROOT=/path/to/RoboTwin
python -m mira_action.eval --list --limit 2
```

<details>
<summary>Prerequisites and renderer details</summary>

- Linux, Python 3.12, [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) 2.6+, matching torchvision, and the CUDA toolkit with `nvcc`.
- Git, `patch`, a C++ compiler, Vulkan, FFmpeg, libGL, GLib, and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) with its task and ALOHA assets.
- The [installer](tools/install.sh) sets up stock nvdiffrast 0.3.3 for simulation and a [patched copy](third_party/nvdiffrast/acc64.diff) with FP64 accumulation and stable topology hashing for the solver.

</details>

## Code layout

All Python modules live under [`src/mira_action`](src/mira_action).

- `train.py`, `trainer.py`, `datasets/`, `models/` and `utils/` handle fine-tuning. The policy in `model.py` uses the same model configuration at inference.
- `eval.py` distributes episodes across local workers. `robotwin/rollout.py` runs the closed loop with the cameras, renderer and execution code in `robotwin/`.
- `solver/core.py` fits the predicted CCM sequence to the ALOHA mesh. For the neural decoder, `model.py` calls the IDM and `robotwin/neural.py` executes its targets.
- `resources/` contains the training configuration, ALOHA geometry, camera settings, 400 training cases and 800 evaluation cases.

## Pretrained checkpoint

Download [`pretrained.pt`](https://huggingface.co/ZeyuanHE/Mira-Action/blob/main/pretrained.pt), our pretrained joint RGB–CCM model.

```bash
export CKPT="$PWD/checkpoints/mira-action"
hf download ZeyuanHE/Mira-Action pretrained.pt vae.safetensors text_encoder.safetensors --local-dir "$CKPT"
hf download ZeyuanHE/Mira-Action --include "tokenizer/*" --local-dir "$CKPT"
```

### Fine-tune

[Collect 50 clean demonstrations per task](docs/data.md#collect-demonstrations) with RoboTwin's cuRobo planner, the [400 training seeds](src/mira_action/resources/clean400.jsonl) and the [head and wrist camera configuration](src/mira_action/resources/tilt10.json).

```bash
export DATA="$PWD/data/robotwin"
export ROBOTWIN_PYTHON=/path/to/robotwin/env/bin/python
bash tools/collect_data.sh --output "$DATA"
```

Fine-tune from [`pretrained.pt`](#pretrained-checkpoint). The VAE and text encoder stay frozen.

```bash
python -m mira_action.train --index "$DATA/indices/train.json" --check-data
torchrun --standalone --nproc-per-node=8 -m mira_action.train \
  --index "$DATA/indices/train.json" \
  --init "$CKPT/pretrained.pt" --output outputs/finetune
```

The default run uses all clean demonstrations for 5 epochs with BF16 FSDP, batch size 42 per GPU and AdamW with cosine decay from `1e-4`. Both streams use bidirectional attention. Each epoch produces a checkpoint in `checkpoints/weights`. The final checkpoint also includes optimizer state in `checkpoints/state`.

For 16 GPUs, run the command on two 8-GPU nodes with a shared output directory. Replace `--standalone` with `--nnodes=2 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port=29500` and set `NODE_RANK` to 0 or 1.

## Evaluate

The [random split](src/mira_action/resources/random800.jsonl) contains 100 seeds and prompts per task. Choose the solver (default) or the neural decoder.

### Download checkpoints

Both methods use [`robotwin.pt`](https://huggingface.co/ZeyuanHE/Mira-Action/tree/main), the Mira Action policy fine-tuned on RoboTwin 2.0. Run these [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) commands from the repository root.

```bash
export CKPT="$PWD/checkpoints/mira-action"
hf download ZeyuanHE/Mira-Action robotwin.pt vae.safetensors text_encoder.safetensors --local-dir "$CKPT"
hf download ZeyuanHE/Mira-Action --include "tokenizer/*" --local-dir "$CKPT"
```

The VAE, text encoder, and tokenizer load from the policy directory by default. Use `--assets` to point to a separate directory.

### Run inference

Preview one scene without loading the policy.

```bash
python -m mira_action.eval --capture-only --limit 1 --output outputs/preview
```

Run the **solver** with the fine-tuned policy.

```bash
python -m mira_action.eval --method solver \
  --wan "$CKPT/robotwin.pt" --devices 0,1,2,3 --workers-per-gpu 1 --output outputs/solver
```

For the **neural decoder**, download the additional decoder weights and pass them to `--decoder`.

```bash
hf download ZeyuanHE/Mira-Action neural_decoder.pt --local-dir "$CKPT"
python -m mira_action.eval --method neural \
  --wan "$CKPT/robotwin.pt" --decoder "$CKPT/neural_decoder.pt" \
  --devices 0,1,2,3 --workers-per-gpu 1 --output outputs/neural
```

For a single prediction, add `--task adjust_bottle --seed 6800000 --cycles 1`. The default is 13 predictions per episode. Use a new output directory for each run and set `--workers-per-gpu` to control concurrency.

The policy observes the current RGB, current CCM and instruction. It predicts eight future nodes at four-frame intervals. Each cycle writes observations, predictions, actions and execution traces. `summary.json` reports successes divided by completed episodes, with errors counted separately.

## License

Mira Action's original code is released under the [MIT License](LICENSE). Third-party code and assets retain their [respective terms](THIRD_PARTY.md). In particular, the [nvdiffrast patch](third_party/nvdiffrast/acc64.diff) and the patched renderer used by the solver are subject to the [NVIDIA license](third_party/nvdiffrast/LICENSE.txt), which restricts use to non-commercial research and evaluation for users other than NVIDIA and its affiliates.

## Acknowledgments

Parts of Mira Action are adapted from [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM). We thank both teams for sharing their code and models.
