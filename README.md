# Qwen4-Thor Tools

[简体中文](README.zh-CN.md) · [Engine](https://github.com/thomas-hiddenpeak/qwen4-thor) · [Contributing](CONTRIBUTING.md)

Run numerical references, explore prefill costs or send a small local Chat
workload independently of the Qwen4-Thor server installation. No tool starts,
stops, installs or upgrades a model or a service.

## Offline checks

Use Python 3.11 or later. Only the numerical references and their tests need
NumPy. Run from a clean checkout in an isolated environment.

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

The four tools originated in
[Qwen4-Thor at c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)
under the [MIT license](LICENSE). This repository maintains them independently.
The client uses the loopback `/v1/chat/completions` HTTP interface.
