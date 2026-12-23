# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [semantic versioning](https://semver.org/).

## [0.3.0] - not released

Not released yet: goes out with the service release that adds the NPU accelerator target, after approval. Takes in
0.2.0 (below), which was never released.

### Added

- `optimize_for_npu`: an NPU accelerator (an M.2 or PCIe module whose compiler takes a float ONNX model) needs less
  compute: `compute_cut` light, medium or high (at least 25, 50 or 70% fewer multiply-accumulates; the numbers work too), `model_type` (classifier or detector),
  `image_scaling`, `color_order` for detectors, an optional `test_data_path`. The model (a float `.onnx` or a
  `.tflite`) and the data (up to 20 GB together) go straight to the service's storage in parts, with progress; the API
  key is never sent to the storage links. An upload that cannot finish stops its run, so it does not hold one of the
  team's two NPU runs. Returns the run id: the run takes up to about 8 hours 10 minutes on a machine of its own.
- `run_status` and `wait_for_run` show an NPU run's state (waiting for a machine, starting, running with its stage,
  finishing) and its result: compute (multiply-accumulates), parameters and the model's measure (top-1 accuracy or
  AP@[.5:.95]) before and after, on how many test samples, and the run's notes. `download` unpacks `optimized.onnx`,
  `report.md` and `README.txt`.
- `list_chips` lists the NPU accelerator target with its compute cuts.

### Changed

- `check_fit`, `lossless` and `optimize` send an NPU accelerator target to `optimize_for_npu` instead of submitting.
- Before anything is uploaded, `optimize_for_npu` asks for `image_scaling` for an ONNX model with image data, and for
  COCO-style json annotations in a detector's zip.

## [0.2.0] - not released

Not released yet: the PyPI and MCP Registry release waits for approval. Takes in the fixes once planned as 0.1.1.

### Added

- `download(run_id, option=N)`: one of the other files a run measured (the service's "Other options", each with what
  it misses), unpacked into `<model folder>/sensorforge/<run id>-option_<n>/`.
- `run_status` and `wait_for_run` list a result's other options, the closest result's headline when a target was
  missed, and the run's targets in the service's words.
- `optimize`: `image_scaling="0..255"` (pixels 0..255, the service's "pixels 0..255"), and a time-per-inference
  goal, `time_ms` with `clock_mhz`, on the chips `list_chips` marks as taking one.
- README: the HTTP API with curl (submit, status, report, download), how images are read (RGB, shorter side scaled
  and the centre cropped), the `.npz` route for any other preprocessing, and what a download holds.

### Changed

- Run lengths as the service states them: quick about 15 minutes for small models, up to about 30; thorough several
  hours on many models, up to about 3 hours 45 minutes; the submit message reads the service's own limits when it
  sends them. Thorough is named as the setting for the best result.

### Fixed

- Run lengths: a thorough run is no longer said to take "up to an hour"; a running thorough run's status no longer
  says so after its first hour.
- A thorough run's first result (the quick search it does first) is shown while the run goes on, and `stop_run` says that
  stopping keeps it; `wait_for_run` waits until the service has recorded such a stop instead of reporting "stopped".
- SRAM notes name the build the service measured on (a Cortex-M4 / M33 / M7 build with CMSIS-NN, or 32-bit RISC-V), as the
  page does. Every result used to say "a 64-bit build: a 32-bit chip needs somewhat less", Cortex-M33 measurements on
  the default chip included.
- An SRAM figure the service could not measure is not shown ("not measured"), in results and in a thorough run's first
  result; an NPU result's SRAM and flash are labelled as the NPU compiler's plan, not as TensorFlow Lite Micro
  measurements.
- Zips the service takes are no longer refused before the upload: an `.onnx` with the `.onnx.data` weights file its
  export wrote, and a firmware project whose model array is in a file not named `model_data.cc` (or written as 32-bit
  words).
- The model size limit is the service's (100 MB by default, and the service's own figure when it states it), not 50 MB;
  the tools read the service's figure before checking a model, so a service that takes larger models is not refused at
  100 MB first.
- Firmware zips are read in bounded time and memory: the C array reader was quadratic on some sources (nested braces,
  long string literals) and held about 250 bytes per model byte; it now reads as the service does, the first values of
  each array for the check before an upload and one whole array, up to 256 MB, for the model's inputs and outputs. The
  check stays within the service's own limits (a zip of sources too large to search is said so before the upload, never
  "holds no model"), reads the largest sources first, leaves out build/, node_modules/ and hidden folders as the service
  does, and takes `= /* comment */ {` and a long comment at an array's start. The shallowest sources are searched first
  (a vendored example model was taken for the project's own), a zip's one top folder is not filtered (a zip of `build/`
  was refused), and two different models at the same level are refused as the service refuses them.
- After a thorough run that found no model within every limit, the next step no longer suggests `effort='thorough'`.
- `optimize` with a zip of images and a float model (every `.onnx`, a float `.tflite`) stops before the upload when
  `image_scaling` is `auto`, and says which values to pass; the service used to end such a run "not supported".
- `check_data` says that audio goes as an `.npz` of the model's input features when a zip holds audio files and no
  images.

## [0.1.0] - 2026-11-24

First release.

### Added

- MCP server over stdio, started with `uvx sensorforge-mcp`, for the hosted SensorForge Optimizer.
- Tools: `list_chips`, `check_fit`, `lossless`, `check_data`, `optimize`, `wait_for_run`, `run_status`, `download`,
  `get_report`, `list_runs`, `stop_run`, `account`.
- Prompt `fit_model_to_chip`: check fit, lossless, check the data, optimize, wait, download.
- Local checks before any upload: file type (PyTorch and Keras files refused with how to export), size limits, zip
  contents, and the data against the model's input and output shapes.
- Streamed uploads with progress notifications; `wait_for_run` reports progress while it waits.
- Downloads unpacked into `<model folder>/sensorforge/<run id>/`, refusing paths outside the folder, links and
  overwrites; nothing downloaded is executed.
- `server.json` for the MCP Registry.

[0.1.0]: https://github.com/sidupreti/sensorforge-mcp/releases/tag/v0.1.0
