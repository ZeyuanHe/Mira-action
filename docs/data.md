# RoboTwin clean training input

## Collect demonstrations

Set `ROBOTWIN_ROOT` to the RoboTwin checkout with ALOHA assets and `ROBOTWIN_PYTHON` to the Python executable in its cuRobo environment. From the Mira Action environment, run the [collection script](../tools/collect_data.sh).

```bash
export DATA="$PWD/data/robotwin"
bash tools/collect_data.sh --output "$DATA"
```

The script plans an expert trajectory for each [clean seed](../src/mira_action/resources/clean400.jsonl) and replays it with the [evaluation cameras](../src/mira_action/resources/tilt10.json). It records RGB and CCM at 15 Hz, includes the final frame and generates 100 seen instructions per scene. Reruns reuse completed episodes and merge them into `indices/train.json`.

### Single episode

```bash
bash tools/collect_data.sh --output data/example --task adjust_bottle --seed 3700000
python -m mira_action.train --task adjust_bottle --index data/example/indices/train.json --check-data
```

## Episode format

Pass a JSON array of episodes to `--index`. Paths can be relative to the index. Each row contains the following fields.

| Field | Value |
| --- | --- |
| task, episode, seed | Task key, episode number and simulator seed |
| hdf5, frames | Episode file and number of recorded frames |
| embodiment, variant | `aloha-agilex`, `clean` |
| task_success, arrays_verified | Both true |
| cameras | `["head_camera", "left_camera", "right_camera"]` |
| canonical_policy | `fixed` |
| canonical_rest_id | `cec0e92b88b36b7cad8f86a9c65a364e06c8412136b6f350675ec66498a08a7d` |
| instruction | Nonempty original label |
| seen | Optional array of alternate instructions for this episode |

Each HDF5 file contains `metadata/json` with `instructions.seen` and `case` (task, episode, seed). Each `observation/<camera>` group has T JPEG byte strings in `rgb`, a [T,240,320,3] array in `ccm` and a [T,240,320] validity mask in `ccm_valid`. Follow the original OpenCV channel convention. The CCM array holds encoded RGB in [0,1] minus 0.5. Invalid pixels become black.

For each arm, normalize XYZ independently on its fixed rest mesh. Map X into [0.12,0.54] on the left and [0.58,1] on the right. Y and Z use [0,1]. Each wrist colors its own links 4–8 and camera housing. Other geometry still occludes. Head RGB/CCM occupy the top 256×320 and each wrist occupies 128×160 below.

The loader samples one seen instruction per window. The order of precedence is an external `--instructions` manifest, the index's `seen` array, then the HDF5 labels. Pass `--instructions` to both `--check-data` and training when using a separate manifest.

Windows start at every frame with a future frame. Sample offsets 0,4,…,32 and repeat the actual last frame for missing RGB/CCM. Padding has a false frame mask. A VAE latent group remains supervised if any frame in it is valid. The original 400 demonstrations produced 57,304 windows and 86 updates per epoch on 16 GPUs with batch 42.
