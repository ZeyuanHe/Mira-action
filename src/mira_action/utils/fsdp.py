"""FSDP setup for the trainable DiT; frozen encoders remain outside FSDP."""

from functools import partial
import torch


def make_fsdp_plugin(model, cfg):
    from accelerate import FullyShardedDataParallelPlugin
    from torch.distributed.fsdp import ShardingStrategy, BackwardPrefetch, StateDictType
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    if not torch.cuda.is_available():
        raise ValueError("FSDP requires CUDA")
    classes = {
        type(m)
        for m in model.dit.modules()
        if type(m).__name__ == cfg.get("fsdp_wrap_class", "DiTBlock")
    }
    if not classes:
        raise ValueError("FSDP transformer wrap class not found in DiT")
    precision = cfg.get("mixed_precision", "bf16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[precision]
    return FullyShardedDataParallelPlugin(
        fsdp_version=1,
        sharding_strategy=getattr(
            ShardingStrategy, cfg.get("fsdp_sharding_strategy", "FULL_SHARD")
        ),
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=classes),
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        mixed_precision_policy={
            "param_dtype": dtype,
            "reduce_dtype": torch.float32,
            "buffer_dtype": dtype,
        },
        state_dict_type=StateDictType.SHARDED_STATE_DICT,
        use_orig_params=True,
        sync_module_states=True,
        limit_all_gathers=True,
        activation_checkpointing=False,  # Wan already checkpoints each block, non-reentrant.
        cpu_offload=False,
    )


def atomic_json_save(payload, path):
    import json
    import os
    from pathlib import Path

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    os.replace(temporary, path)


def restore_sharded_optimizer(dit, optimizer, state_dir):
    from pathlib import Path
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.optimizer import load_sharded_optimizer_state_dict

    with FSDP.state_dict_type(dit, StateDictType.SHARDED_STATE_DICT):
        state = load_sharded_optimizer_state_dict(
            model_state_dict=dit.state_dict(),
            optimizer_key="optimizer",
            storage_reader=FileSystemReader(str(Path(state_dir) / "optimizer_0")),
        )
        flattened = FSDP.optim_state_dict_to_load(dit, optimizer.optimizer, state["optimizer"])
        optimizer.load_state_dict(flattened)


from contextlib import contextmanager


@contextmanager
def preserve_validation_rng(device):
    """Checkpoint-before-preview must resume the same training RNG stream."""
    import random
    import numpy as np

    python_state, numpy_state = random.getstate(), np.random.get_state()
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
