# Qwen4-Thor Tools

[简体中文](README.zh-CN.md) · [Engine](https://github.com/thomas-hiddenpeak/qwen4-thor) · [Contributing](CONTRIBUTING.md)

Run numerical references, explore prefill costs or send a small local Chat
workload independently of the Qwen4-Thor server installation. No tool starts,
stops, installs or upgrades a model or a service.

## Offline checks

Use Python 3.11 or later. The default offline tests and numerical references use NumPy. Run from a clean checkout in an isolated environment.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python -IB tools/gdn_chunked_ref.py
.venv/bin/python -IB tools/mrope_ref.py
.venv/bin/python -IB tools/roofline_prefill.py
.venv/bin/python -IB -m unittest discover -v -s tests
```

The GDN reference compares the chunked updates with the sequential recurrence.
The MRoPE example checks mixed image, video and text positions. The roofline
report uses historical assumptions and produces an estimate. Running it
performs no hardware measurement. Tests use synthetic inputs and a simulated
transport. They need no engine checkout, GPU, model or service.

## Generate optional CPU test fixtures

Use a separate Python environment with NumPy, Pillow and Transformers. The video
processor also needs CPU PyTorch and torchvision. Tested with Python 3.12, NumPy
2.5.2, Pillow 12.3.0, Transformers 5.16.1, torch 2.14.0+cpu and torchvision
0.29.0+cpu. Set `MODEL_DIR` to the directory containing the local Qwen3.8-Flash-Next
video processor metadata. Only this JSON file is read. No weights are loaded.

```sh
python3 -IB tools/vision_processor_ref.py --output build/images
python3 -IB tools/video_processor_ref.py --config "$MODEL_DIR/video_preprocessor_config.json" --output build/videos
```

Use fresh output directories outside the model and keep generated files local.
The image tool produces two PNG and text pairs. The video tool produces 27 PNG
frames and a JSON reference covering six cases. Allow about 250 MiB for the outputs.
These fixtures exercise preprocessing, independently of model inference.

## Local Chat workload

Use an authorized loopback server. For shared Thor development, hold the
[engine's GPU lease](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md)
across startup, requests and shutdown. The tool sends real requests, uses
only the standard library, and never retries a generation.

```sh
python3 -IB tools/loadtest.py --port 8000 --model qwen3.8-flash-next \
  --concurrency 2 --requests 4 --max-tokens 32
```

The report counts completion tokens and wall time. Use the engine's formal
evaluation process for performance decisions.

## Origin and interface

The six tools originated in
[Qwen4-Thor at c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)
under the [MIT license](LICENSE). This repository maintains them independently.
The client uses the loopback `/v1/chat/completions` HTTP interface.
