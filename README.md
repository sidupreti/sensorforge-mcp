# sensorforge-mcp

<!-- mcp-name: io.github.sidupreti/sensorforge-mcp -->

We shrink models to fit edge devices. This MCP server lets your coding agent (Claude Code, Cursor, VS Code, Claude
Desktop, Windsurf, Cline) send a trained `.tflite` or `.onnx` model to the hosted SensorForge Optimizer and unpack the
result into your project: a TensorFlow Lite Micro model and its C sources that need less SRAM and flash, within the
accuracy limit you set, with every figure measured by running the file.

The server runs on your machine over stdio. It reads the model and data files you name, calls the SensorForge service
with your API key, and writes the results next to your model. The optimizer itself runs on the service.

## Get an API key

Sign in at <https://sensorforge.dev/optimize/app> and create a key under **API keys** (a name is optional; press
**Create key**, then **Copy**: the key is shown once). Keys start with `sfk_`. A key acts as you, on your account's plan:
it runs Check fit, Lossless and Optimize and reads their results; it cannot make keys or change billing. Keep it out of
your repository: pass it as an environment variable, as in the configurations below. If one leaks, revoke it on the same
page.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (for `uvx`). Python 3.10 or newer is fetched by
uv if you don't have it.

**Claude Code**

```bash
claude mcp add sensorforge -e SENSORFORGE_API_KEY=sfk_... -- uvx sensorforge-mcp
```

**Claude Desktop** (`claude_desktop_config.json`), **Cursor** (`~/.cursor/mcp.json`, or `.cursor/mcp.json` in a
project), **Windsurf** (`~/.codeium/windsurf/mcp_config.json`) and **Cline** (MCP Servers, Configure,
`cline_mcp_settings.json`) all take the same block:

```json
{
  "mcpServers": {
    "sensorforge": {
      "command": "uvx",
      "args": ["sensorforge-mcp"],
      "env": { "SENSORFORGE_API_KEY": "sfk_..." }
    }
  }
}
```

**Claude plugin**: this repository is also a plugin, with the server above and a `fit-model-to-chip` skill. It asks for your
key once and keeps it in your system's credential store. The plugin runs `uvx sensorforge-mcp` on your machine; it loads in
Claude Code and in Cowork sessions on your computer, not in claude.ai chat.

**VS Code** (`.vscode/mcp.json`; VS Code asks for the key once and stores it):

```json
{
  "inputs": [
    { "type": "promptString", "id": "sensorforge-key", "description": "SensorForge API key", "password": true }
  ],
  "servers": {
    "sensorforge": {
      "type": "stdio",
      "command": "uvx",
      "args": ["sensorforge-mcp"],
      "env": { "SENSORFORGE_API_KEY": "${input:sensorforge-key}" }
    }
  }
}
```

Restart the client (or reload its MCP servers), then ask it to list the SensorForge tools.

## What to ask

- "Will `models/kws.tflite` fit on an nRF54L15? Check it with SensorForge."
- "Run SensorForge lossless on `models/kws.tflite` for the nrf5340 and put the C files in `firmware/model/`."
- "Optimize `models/kws.tflite` for the esp32s3 with `data/kws.npz`: least SRAM, at most 1 point of accuracy lost,
  thorough. Check the data first."
- "Optimize `models/classifier.onnx` for the nrf54l15 with `data/images.zip`; it was trained on ImageNet mean/std."
- "What's left on my SensorForge account today?"

The server also has a prompt, `fit_model_to_chip`, that walks the agent through every step (in Claude Code:
`/mcp__sensorforge__fit_model_to_chip`). For a repository, drop [`examples/AGENTS.md`](examples/AGENTS.md) into your
project so any agent knows the flow.

## Tools

| Tool | What it does |
|---|---|
| `list_chips` | The chips you can target, with each one's SRAM and flash budget. |
| `check_fit` | Does the model run on a chip, and in how much SRAM and flash? Seconds; no data. |
| `lossless` | Less SRAM and flash, outputs bit-identical to yours; no data. Waits, downloads and unpacks. |
| `check_data` | Checks your data file against the model, locally. Nothing is uploaded. |
| `optimize_for_npu` | For an NPU accelerator (an M.2 or PCIe module whose compiler takes a float ONNX model): the most accurate network with a `compute_cut` of `light`, `medium` or `high` (at least 25, 50 or 70% fewer multiply-accumulates; the numbers work too), as a float ONNX file with the same inputs and outputs as yours. Uploads the model and data (up to 20 GB together) and returns a run id; the run takes up to about 8 hours 10 minutes. `model_type`, `image_scaling`, `color_order` (detectors), `test_data_path`. |
| `optimize` | The smallest model within your accuracy limit, retrained on your data. Returns a run id at once. `effort`: `thorough` for the best result (several hours on many models, up to about 3 hours 45 minutes) or `quick` (about 15 minutes for small models, up to about 30). Optional goals: `ram_kb`, `flash_kb`, and `time_ms` (with `clock_mhz`) on the chips `list_chips` marks. |
| `wait_for_run` | Waits for a run (up to 10 minutes per call) and returns the result; call again while it says still running. |
| `run_status` | A run's state now: place in the queue, running, or the verdict with before → after figures and any other options the run measured. |
| `download` | Unpacks a finished run into `<model folder>/sensorforge/<run id>/` and says what each file is for. `option=N` takes one of the run's other options instead. |
| `get_report` | The run's full report (markdown). |
| `list_runs` | Your recent runs. |
| `stop_run` | Stops a queued or running run. A thorough run stopped after its first result (its quick search) keeps that result. |
| `account` | Your plan, this month's usage, and the runs left today. |

**For the best result**, run `optimize` with `effort="thorough"` and a good amount of labelled data: a few hundred
samples per class is enough to measure accuracy; a thousand or more per class, if you have them, gives the retraining
more to learn from and judges your accuracy limit more precisely. Thorough runs the quick search first, so a first
result shows while it goes on. Quick is for a sooner answer, and for plans without thorough runs.

What a download holds (the report's "Which file to use" line names the files in yours):

- the model for TensorFlow Lite Micro (`optimized_tflm.tflite`, or `<model>_lossless.tflite` from `lossless`), the file
  to deploy;
- `c/`: `model_data.cc` / `model_data.h` (the model as a C array), `model_ops.h` (the operators to register, the
  input and output scale and zero point, the tensor arena size) and `INTEGRATION.md` (how to build it in); when the
  file uses SensorForge's operator library, its C file is in `c/` too and the firmware compiles it in (the report says
  which file);
- when it does, the same model with TensorFlow Lite Micro's own operators only (`*_standard_ops.tflite`, sources in
  `c_standard_ops/`), and a `*_for_converters.tflite` for vendor converters and desktop LiteRT;
- sometimes `c_no_interpreter/`: the same model as C++ with no interpreter, when that passed its check;
- the report (`report.md` or `lossless.md`).

On the trial plan the results and the report are shown, and downloads come with the paid plans.

## NPU accelerators: optimize_for_npu

For an NPU or AI accelerator with its own memory, whose compiler takes a float ONNX model, memory is not the limit:
compute is. `optimize_for_npu(model_path, data_path, compute_cut="medium", ...)` gives back the most accurate network the
service can make with that cut (medium: at least 50% fewer multiply-accumulates), as `optimized.onnx` (same input and output names
and shapes as yours), with the model's measure before and after on your test data. Thorough only; part of the Team and
Vendor plans; two NPU runs per team at a time.

- **Model**: a float `.onnx` with its weights inside the file, or a `.tflite`. Detectors: YOLOX-style or YOLOv5-style,
  one output.
- **Classifier data**: a `.zip` of class folders (`train/` and `test/` folders fix the test set), or an `.npz` (X, y).
- **Detector data**: a `.zip` of photos with COCO-style json annotations, best as `train/` and `val/` folders, each
  with its json and photos; the json's categories in ascending id order are the model's classes.
- **image_scaling**: YOLOX (original export) `0..255`; YOLOv5 `0..1`; torchvision / timm ImageNet classifiers
  `imagenet`. **color_order** (detectors): YOLOX `bgr`, YOLOv5 `rgb`.
- **For the best result**, plenty of labelled data: 1,000 or more images per class for a classifier; thousands of
  labelled photos for a detector (tens of thousands is better).

## Data for optimize

**Images**: a `.zip` of folders, one per class, holding JPEG or PNG files (`person/`, `no_person/`, ...). Folder names
in alphabetical order map to the model's outputs 0, 1, 2, ... To fix the test set yourself, put `train/` and `test/`
folders in the zip, each with the class folders; otherwise a fifth of each class is held out as the test set. Each image
is read in RGB order and resized to the model's input by scaling its shorter side to fit and cropping the centre.
A float model (every `.onnx`, a `.tflite` with a float input) does not say how its pixels were scaled in training: pass
`image_scaling` to `optimize`: `0..1`, `-1..1`, `0..255` or `imagenet` (ImageNet mean/std), whichever the model was
trained with. An int8 `.tflite` carries its input scaling; leave `image_scaling` at `auto`.

**Any other preprocessing** (BGR order, letterboxing, a squash resize, your own mean and std): preprocess the images
yourself and send them as an `.npz`, as below. `X` is then the model's float input exactly as your pipeline feeds it
(channels-last `(N, H, W, C)` for a `.tflite`; channels-first `(N, C, H, W)` for an `.onnx`), and `y` the class index.

**Audio, sensors and anything else**: an `.npz` with `X`, the model's inputs exactly as your front end produces them
(float32, one row per sample, in the model's input shape), and `y`, each sample's class index in the model's output
order. Add `X_test` / `y_test` for a fixed test set. Without `y`, your model's own answers become the labels.

```python
import numpy as np
np.savez("data.npz", X=features.astype("float32"), y=labels.astype("int64"))
```

Detectors, autoencoders and regression models: pass `output="values"`; `y` is not needed. A few hundred samples per
class are enough to measure accuracy; more helps the retraining. `check_data` checks all of this before you upload.

## Limits

- Model files up to 100 MB (`.tflite`, `.onnx`, a `.zip` of an `.onnx` with the `.onnx.data` weights file its export wrote, or a
  `.zip` of a firmware project whose `.cc` / `.c` / `.h` file holds the model as a C array). PyTorch and Keras files are not
  accepted: export to `.tflite` or `.onnx` first.
- Data up to 500 MB (`.npz` or `.zip`; a zip may unpack to 2,000 MB). A run loads at most 2 GB of it: an `.npz` as
  float32, images as 8-bit pixels at the model's input size (about 75,000 images at 96×96 RGB, about 14,000 at 224×224).
- An Optimize run stops at the service's limit: 30 minutes for quick, 3 hours 45 minutes for thorough (`account`
  shows the service's figures). Time waiting in line comes on top.
- Runs per day depend on your plan; `account` shows what is left and when the next run is free.

## Without an agent: the HTTP API

The tools call the service's HTTP API, which you can call yourself with the same key. The base address is
`https://sensorforge.dev/optimize`; every call sends `Authorization: Bearer sfk_...`.

```bash
export SENSORFORGE_API_KEY=sfk_...          # from the app page, API keys
B=https://sensorforge.dev/optimize
# submit (the text fields first, then the files); the answer is {"id": ..., "status": "queued", "position": ...}
curl -H "Authorization: Bearer $SENSORFORGE_API_KEY" \
     -F kind=optimize -F target=nrf54l15 -F effort=thorough -F max_drop=1 \
     -F model=@model.tflite -F data=@data.npz  $B/api/jobs
curl -H "Authorization: Bearer $SENSORFORGE_API_KEY" $B/api/jobs/RUN_ID                  # status and figures (JSON)
curl -H "Authorization: Bearer $SENSORFORGE_API_KEY" -o report.md $B/api/jobs/RUN_ID/report    # the report (markdown)
curl -H "Authorization: Bearer $SENSORFORGE_API_KEY" -OJ $B/api/jobs/RUN_ID/download            # the result (.zip)
```

`kind` is `fit`, `lossless` or `optimize`; `target` a chip name from `GET /api/targets`. Optimize also takes `max_drop`
(accuracy points, default 1), `effort` (`quick` or `thorough`), `minimize` (`ram`, `flash` or `both`), `task` (`auto`,
or `dense` for models that output values), `norm` for image zips (`zero_one`, `minus_one_one`, `zero_255`,
`imagenet`), and the goals `ram_kb`, `flash_kb`, `target_ms` and `clock_mhz`. `GET /api/me` shows the plan, the
day's runs and the limits; `GET /api/jobs` lists runs; `POST /api/jobs/RUN_ID/stop` stops one; `GET
/api/jobs/RUN_ID/download?option=N` takes one of a result's other options. Errors come back as `{"error": "..."}`
with an HTTP status: 401 for a key that is not valid, 402 for something outside the plan, 422 for a setting the run
needs, 429 for a daily limit (with `Retry-After`).

## Privacy Policy

**What is collected.** The server reads only the files you name. `check_fit`, `lossless` and `optimize` upload the model, and
`optimize` also uploads your data file, to the SensorForge service over HTTPS. `check_data` runs on your machine and uploads
nothing. Your API key is sent only to the SensorForge service.

**How it is used and stored.** The service uses your uploads to run the job you asked for, each in its own folder. Your runs,
reports and optimized models are visible only to your account. Locally the server keeps a short list of your run ids and
model paths in `~/.sensorforge-mcp/runs.json`, so downloads land next to the right model. Nothing it downloads is ever run.

**Who else handles it.** The service and its storage run on Railway, Vercel routes traffic to it, and sign-in is by Clerk.
Your models and data are not sold or shared with anyone else.

**How long it is kept.** As set out in SensorForge's privacy policy, https://sensorforge.dev/privacy. You can ask for your
files to be deleted at any time at sid@sensorforge.dev.

**Contact.** sid@sensorforge.dev. EdgeForge LLC.

## Settings

| Variable | |
|---|---|
| `SENSORFORGE_API_KEY` | Your key (required). |
| `SENSORFORGE_URL` | The service, default `https://sensorforge.dev/optimize`. |
| `SENSORFORGE_MCP_HOME` | Where the run list is kept, default `~/.sensorforge-mcp`. |
| `SENSORFORGE_LOG` | Log level on stderr, default `WARNING`. |

## License

Apache-2.0. Copyright 2026 EdgeForge LLC. See [LICENSE](LICENSE).
