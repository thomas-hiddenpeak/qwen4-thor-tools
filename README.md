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

## English METEOR reference

Use Python 3.12 to reproduce the original scores. Only the standard library
is required. Supply the [NLTK WordNet 3.0 corpus archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip)
locally. The converter checks the archive and the resulting table before
creating a new file. Existing output is never overwritten.

```sh
python3 -IB tools/prepare_meteor_lexicon.py wordnet.zip meteor-3.0.zlib
echo '{"input":"blue car","reference":"blue auto","meteor_work_budget":285}' | python3 -IB tools/meteor_ref.py meteor-3.0.zlib
```

Each input line is a JSON object of at most 32 MiB, including its newline.
Use a nonnegative integer work budget. The example yields a score of 0.9375
and uses 285 units. An insufficient budget yields a null score and zero work.
Run this offline diagnostic on trusted data. It has no service sandbox.
No corpus or generated table is distributed here. The expected table SHA-256
is `fe649820402b5d695d52527419c0aafd378ecca06591b9cd3418ba3b2121ca9e`.

The [original scorer](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/f2d2870bc3143479ddaa8fda36825c1d8c7d4f69/src/server/eval_meteor.py)
and converter came from the MIT-licensed engine at `f2d2870bc`. The CLI adds
explicit table selection, input checks and exclusive output creation.
The [NLTK 3.9.2 Porter implementation](https://github.com/nltk/nltk/blob/3.9.2/nltk/stem/porter.py)
retains the default extensions, with the abstract base class and demonstration
removed. See the [Apache 2.0 license](third_party/licenses/nltk-porter/LICENSE.txt)
and the [Princeton WordNet terms](third_party/licenses/wordnet/LICENSE).

## Origin and interface

The first six tools originated in
[Qwen4-Thor at c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)
under the [MIT license](LICENSE). This repository maintains them independently.
The client uses the loopback `/v1/chat/completions` HTTP interface.

## Rebuild regex Unicode data

Supply the extracted [regex-syntax 0.8.8 archive](https://static.crates.io/crates/regex-syntax/regex-syntax-0.8.8.crate)
locally. This offline Python 3.11+ converter uses the standard library.
It checks the Unicode 16.0.0 inputs and license against pinned digests before
reading the data tables. It never builds the crate or overwrites an output.

~~~sh
python3 -IB tools/regex_unicode.py regex-syntax-0.8.8/src/unicode_tables unicode.inc
sha256sum unicode.inc
~~~

Expected SHA-256 is
`5b5e0fa5dcc2d7a10f50886af881731446da212e504a5beb3f621c97534fb881`.
The output contains property aliases, inclusive intervals and simple case
mappings. Keep the [data and source notices](third_party/licenses/regex)
with redistributed tables. The engine builds with its checked-in data.
