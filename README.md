# Qwen4-Thor Tools

[简体中文](README.zh-CN.md) · [Engine](https://github.com/thomas-hiddenpeak/qwen4-thor) · [Contributing](CONTRIBUTING.md)

Use standalone clients, numerical references and load tools without an engine checkout.
The separate qualification sources support engine developers. Some historical
procedures can launch models, stop services or change device state. Read the
[workspace instructions](#engine-development-and-qualification) first.

## Engine development and qualification

Use the standalone clients below directly. Only engine development, archived
experiments, optional pre-v29 compatibility and release qualification need
the [engine sources](https://github.com/thomas-hiddenpeak/qwen4-thor).
The original [public tree](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/020d6b9b64521c2de5171b73578774c6e4e2c06f)
supplied [7,272 original paths](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/blob/28d4da614860afe7bede705d4f6cb333391649c5/engine/sources.tsv). The manifest records the Git mode,
blob ID, SHA-256, original path and location here, separated by tabs. It reuses
45 identical files from the standalone tools and isolates ten same-name
variants under `engine/`. The MIT license and
[upstream notices](third_party/engine-notices) accompany the sources.

### Prepare an isolated checkout

Use Linux, Python 3.11 or newer and Git. From the root of a **native engine**
checkout after the split, choose a fresh output path. Use the exact tools
revision in the engine workflow. A newer tools checkout may have different
files. Fetch only during setup. A local copy with the same commits also works.
If the output is inside the engine checkout, it must be under a
`.q4t-work/` directory within that checkout. An external scratch volume
can use its own `.q4t-work/` directory.

```sh
pin=$(awk '/repository: thomas-hiddenpeak\/qwen4-thor-tools$/ {getline; print $2}' .github/workflows/change-checks.yml)
test "${#pin}" = 40 &&
  git clone --no-checkout https://github.com/thomas-hiddenpeak/qwen4-thor-tools.git .q4t-work/pinned-tools &&
  git -C .q4t-work/pinned-tools switch --detach "$pin" &&
  python3 -IB .q4t-work/pinned-tools/tools/engine_workspace.py --engine . --output .q4t-work/qa
```

The last command runs offline. It verifies both workflow pins, source bytes
and modes, and adds only missing files to a local Git tree. Conflicts stop
preparation. The new linked worktree shares the original Git directory and
GPU lock. It has a detached local commit to support tools reading Git
objects. Its parent is the actual engine revision. Do not publish the local
commit, use it as a deployment identity, or develop on it. Edit the owning
repository instead. The builder does not install, run or replace any service.

```sh
git -C .q4t-work/qa rev-parse HEAD HEAD^
(cd .q4t-work/qa && python3 -IB tools/ci/serve_handoff.py --check)
```

Keep the working directory for active jobs and version-bound evidence.
Remove a disposable clean worktree with `git worktree remove .q4t-work/qa`
only after checking untracked and ignored outputs. Original evidence, installed
packages, user data and long-run plans stay in their original locations.
Do not copy them into this repository. Historical scripts may reference
old paths, modify service state, require administrator rights or access a GPU.
Inspect each procedure and follow its original prerequisites and lease rules.
Never bulk-run imported scripts. To reproduce an older environment, use
the exact engine and tools revisions that issued it.

To audit this checkout alone, run `python3 -IB tools/engine_workspace.py --check`
here. The [current manifest](engine/sources.tsv) tracks later reviewed changes.
Use `--check-origin --engine /path/to/engine` in place of `--check` to also
compare the first transfer at `28d4da614` with the original engine objects.
Keep both original commits locally. Client-only operations need no engine.

### Cross-check Qwen4-35B-A3B NVFP4 text

Use the RadixArk export at `b5e5f103d0413640b83981af5b9cb932fd0e6d53`.
These offline diagnostics use PyTorch with CPU float8 support, safetensors and
tiktoken. They never import code from the model directory. The engine and the
recorded-result verifier both work without these packages.

For a new capture, follow the [engine GPU lease rules](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md).
Use a fresh private working directory. Run `q4t_text_capture "$MODEL" "$CAPTURE"`
and run `q4t generate "The capital of France is" --model-dir "$MODEL" --no-mtp --max-prefill 512 --max-tokens 2`
with `Q4T_MLP_DUMP=diag Q4T_MOE_DUMP=diag` in the trace directory.
The traces contain private intermediate tensors. Keep them local.

```bash
python3 -IB tools/qwen4_text_boundaries.py "$MODEL" "$CAPTURE" "$TRACE"
python3 -IB tools/qwen4_text_reference.py "$MODEL" --capture "$CAPTURE" --next
```

The first command checks each layer, routing and decoded state against known
inputs. The second propagates a separate CPU trajectory with W4A4 experts.
Both cover short text only. On the first Thor candidate the greedy tokens
matched, but the unconditional logit errors exceeded 15% and the second
command exited nonzero. The ordered FP32 candidate must pass the original
15% limit separately on both steps. The paired verifier retains the earlier
failures, checks the new trace and verifies the tool response against both
the project version and a synthetic control. The numerical commands are
unchanged. Do not transfer these results to NVIDIA's different payload.

For the single-stream HTTP matrix in the paired engine workspace, add
`--qwen4-35b` to `tools/evalscope/run_acceptance.py`. Pass the checkpoint
root as `--model-dir`. The client uses its local `tokenizer-compat` directory
and checks the `qwen4-35b-a3b` ID on requests and responses. The baseline
uses plain decoding and resident experts. Only on a matching experimental
engine, add `--mtp --mtp-k 3` to test a single slot with the full head.
For performance runs the driver matches each response ID to the server's
acceptance histogram and records the plain tail in `mtp-activity.json`.
For a separate timing diagnostic, also pass `--mode performance --perf-lengths
1024 --perf-repeats 1 --mtp-phase-timing`. Exclude it from speed comparisons.
Use references generated with this model. The default
profile and existing Flash reference files remain unchanged.

For exact-length retrieval, prepare the 11 prompts once with the local
tokenizer and reuse the directory with `--fixtures` on both sides. When
retokenization skips the target length, the generator retries from the
next complete filler record, at most three times. The template, insertion
depth, unique answer, exact server token count and stop checks still apply.

In the paired workspace for [engine #1730](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1730)
run `python3 -IB docs/evidence/qwen4-35b-perf-20261229/verify.py` to replay
the retained HTTP, numerical and GPU timing records offline. The verifier
does not infer statistical equivalence or grant deployment approval.

### Compare the Qwen4 35B reference workload

For the January 2 ordinary 16K trace, run
`python3 -IB tools/qwen4_ordinary_trace.py DIRECTORY` on the engine's
`docs/evidence/qwen4-35b-ordinary-flow-20270102` directory. To reconstruct
the aggregates locally, add `--exports Q4T.sqlite VLLM.sqlite` with both
original Nsight Systems exports. The tool checks their identities and reads
them offline. It includes interim vocabulary projections in prefill and
reports overlapping expert work once in `moe.union`. With the same exports,
add `--budget` for JSON showing first-window activity, the union of six
projection kernels, remaining activity and gaps across all streams. These
intervals describe the observed schedule. With `--transfers` in place of
`--budget`, correlate the 124 synchronous prefix copies and four FP8 uploads
with their host calls. The gaps include work outside CUDA and cannot isolate
storage latency. Use the original uninstrumented
HTTP results for the performance decision.

For the C8 experiment use `python3 -IB tools/qwen4_ordinary_trace.py DIRECTORY
--expert-order` on `docs/evidence/qwen4-35b-output-pack-20270102`. This checks
the published timeline and expert summary. Add `--exports Q4T.sqlite C8.sqlite`
to reconstruct the packed output projections and the order of the shared
and routed experts from the two original q4t exports. Each trace covers 40
layers over the last 225 decode steps. The reported span includes concurrent
work from the joint projection through the final merge.

To separate overlapping activities, run `python3 -IB
tools/qwen4_ordinary_trace.py DIRECTORY --exclusive` with
`docs/evidence/qwen4-35b-terminal-20270102` and the two adjacent trace
directories. The report checks the first window and the last 225 decode
steps. A plus sign joins groups active at the same time. Each interval
counts once. Add `--exports Q4T.sqlite VLLM.sqlite` or
`--exports Q4T.sqlite C8.sqlite` to rebuild the corresponding two reports
from the original workers. The tool checks the third report against its
public timeline. These durations alone cannot predict a speedup.

For a non-speculative reference, run
`python3 -IB tools/qwen4_plain_reference.py RESULTS plain.json --port PORT`
against a fresh loopback vLLM instance with speculative decoding disabled.
Run the server and client inside one exclusive engine GPU lease. Retain the
effective engine configuration and shutdown evidence separately. This client
reuses the original requests below, including the 256-token limit and ignored
EOS. It checks all input IDs before generating, requires one success per
request and rejects prefix hits and draft activity. It does not save prompts
or generated text. Compare with ordinary q4t decoding first and keep the
historical MTP3 series separate. Report expert precision for both systems.

From this repository, run
`python3 -IB tools/qwen4_reference_speed.py RESULTS summary.json` on local
vLLM `samples_qwen4_mtp3_kv6_qwen4-chat-v1_{1024,4096,16384}.jsonl` captures.
The tool checks two warmups and three independent measured prompts per length.
It reports the first and last nonempty stream times, decode rate and total
time without retaining prompts or generated text. Use a fresh output file.

Add `--frame-timing` to include the arrival time of the second nonempty
output, the initial gap and the largest gap between nonempty outputs, in
seconds. Each tier reports the median of each per-request measurement after
warmup. One output can contain multiple tokens. This option works with the
saved vLLM captures and live q4t responses. Omit it for the original report
format. Keep the server's draft settings and acceptance records with the run.

For live replay add `--port PORT --tokenizer MODEL/tokenizer-compat/tokenizer.json`
in an environment with Python `tokenizers`. Use a fresh loopback q4t server
under the same engine GPU lease, one slot, 4096 prefill, 17664 context and
no MTP. Preflight must reproduce every token ID using the messages or the
rendered prompt. Early EOS fails the 256-token comparison. Check server
cache events and shutdown separately. vLLM used MTP and ignored EOS.

In the paired engine workspace, use
`python3 -IB docs/evidence/qwen4-35b-speed-20261230/verify.py` to audit
[the ordered candidate](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1732)
offline. The five-tier decision and reference speed comparison are separate.

For the subsequent hyperconnection and single-row projection changes,
use `python3 -IB docs/evidence/qwen4-35b-hc-20261230/verify.py` in the
corresponding paired workspace. It checks both pilots, the numerical
captures, the per-tier comparison and the output hashes for the original
15 natural prompts. It also distinguishes the previous 61 host checks
from three skipped Flash file checks.

For the subsequent non-speculative staging study, run
`python3 -IB docs/evidence/qwen4-35b-staging-20261230/verify.py` in its
paired workspace. It checks the standalone and combined pilots separately,
the sparse attention and model comparisons, and the five-tier rejection.
A successful replay confirms the recorded decision. Compare the qualified
engine with the plain vLLM series separately from this experiment.

For the eight-row hyperconnection injection experiment, run
`python3 -IB docs/evidence/qwen4-35b-inject-20261230/verify.py` in the paired
workspace. It checks the first uncached request separately at each length,
ordinary decoding, ordered arithmetic, retrieval, memory and cleanup. It
compares input and output identities with the previous q4t and reports
time to first token, decode rate and total time against vLLM with speculation
disabled. The comparison uses only the recorded requests and needs no GPU.
The five server log digests link each request for plain decoding to its
effective startup mode. The pilot protects median decode at 1K and requires
a 2% gain at 4K.
The full run requires at least 2% faster median decode at every length.

For the single-token GDN input projections, run
`python3 -IB docs/evidence/qwen4-35b-gdnrow-20261230/verify.py` in the
paired workspace. The offline replay checks the 18 projection cases, 45
captures, CPU comparison, retrieval, memory and effective non-speculative
mode. Every length exceeded the 2% median decode target against the
injection build. The first 200K request took longer overall, stopping
the trial before natural prompts. A successful replay verifies this
NO_GO decision and reports the first-token differences separately.

For the combination of narrow prefill tiles and joint single-token
projections, use `python3 -IB docs/evidence/qwen4-35b-joint-20261230/verify.py`
with the corresponding engine evidence. The baseline is the qualified
injection build. The offline replay checks the first request separately
from the median, requires a 5% median decode gain at each length and
checks all 23 projection cases. It keeps comparisons with plain vLLM
separate from the decision against the parent.

For the single-token router and shared expert projections, run
`python3 -IB docs/evidence/qwen4-35b-moein-20261230/verify.py` in the
paired workspace. Compare with the joint build above. The single-token
study requires at least 2% faster median decode at each length, shorter
first and median end-to-end times and all 24 projection checks. Review
the reported first-token changes separately, including prefix hits.
The first 44K and 200K requests took longer overall. A successful audit
must reproduce both misses and the NO_GO decision. The study stopped
before natural prompts, so no new comparison with vLLM was made.

For the asynchronous prefill and single-token MoE experiment, run
`python3 -IB docs/evidence/qwen4-35b-overlap-20261230/verify.py` in the
paired workspace. Replay the standalone prefill stop first. Only the
combination proceeds to 27 projection checks, retrieval and five input
lengths. Check every uncached first token, the first and median total
times and a 5% minimum median decode gain at each length. The verifier
checks that the server actually disabled MTP. The first 44K request took
longer to deliver both its first token and its full response. The replay
must reproduce the stop and reject any subsequent natural-prompt run.

For the separate prefix-save, hyperconnection and full-vocabulary pilots,
run `python3 -IB docs/evidence/qwen4-35b-writecheck-20261231/verify.py` in the
paired workspace. The replay checks the requested and effective MTP
settings, matches each build to the correct parent requests and reports
the decisions separately. It distinguishes logical write lengths from
cumulative file allocation. A shorter cache write cannot qualify a decode
change. All three studies use ordinary generation.

To replay the GDN and resident expert prefill experiments, run
`python3 -IB docs/evidence/qwen4-35b-arena-20261231/verify.py` in the
paired workspace. The first two builds stopped after their pilots. The
third reused idle expert workspace and passed the numerical gate. Review
the first-token times for cold requests separately from prefix hits.
Compare requested CUDA bytes with the original build at each stage.
The optional `--emit-probes ENGINE_ROOT` mode reads the measured Git
revision and reconstructs two diagnostic sources in a new
`.q4t-work/arena-probes` directory. It never starts a model or uses a GPU.

To review the combined ordinary 35B path, run
`python3 -IB docs/evidence/qwen4-35b-balance-20261231/verify.py` in the
matching workspace. The replay checks every tier's cold first token,
decode rate and end-to-end time. It also checks the 44K shared prefix
save, checksum and cancellation tests, actual MTP settings and device
leases. Natural input comparisons require all earlier checks to pass
and use the separately verified vLLM run with speculation disabled.
Use `--emit-probes ENGINE_ROOT` with the measured Git revision present
to recreate six diagnostic sources in a new
`.q4t-work/balance-probes` directory. The cache suite covers failures
before writes. The separate CPU probe checks positive short counts
against real direct I/O. Neither command needs a GPU.

To replay ordinary 35B inference with staged KV writes, run
`python3 -IB docs/evidence/qwen4-35b-kv-stride-20261231/verify.py` in
the paired workspace. It checks the timing of cold requests separately
from cache hits, the saved byte ranges, recovery and output identity.
It runs offline without loading a model.

For the 35B prefill experiment that unrolls 32 channels, run
`python3 -IB docs/evidence/qwen4-35b-channel-slab-20261231/verify.py`
in the paired workspace. This replays the six HTTP responses and checks
why the candidate was rejected. With both original executables and CUDA
tools available, add `--inspect CONTROL CANDIDATE` to verify the generated
instructions. Neither check runs inference.

Run `python3 -IB docs/evidence/qwen4-35b-qsa-heads-20261231/verify.py`
in the paired workspace to review the eight-head sparse attention pilot.
The offline check covers every output coordinate, the ordinary decode and
cold latency targets, and instruction reports for the 8- and 12-head
kernels. With the original executables and CUDA tools, add
`--inspect CONTROL CANDIDATE` to regenerate both reports without inference.

To trace one recorded 35B request, use the paired workspace and the
engine's exclusive GPU guard. Invoke `tools/evalscope/profile_http.py`
with `--qwen4-35b --lengths 4096`, the original `--accepted-run`,
`--binary`, `--model-dir`, a free loopback `--port` and a new
`--output` under `.q4t-work/`. Use only trusted local five-tier results
and the identical executable. This option requires one ordinary slot,
8192 prefill, 208896 context, the original tokenizer and no speculation.
The default Flash replay remains separate. Nsight Systems is a developer
tool. Keep traces private and use uninstrumented runs for speed claims.
In the paired workspace run
`python3 -IB docs/evidence/qwen4-35b-decode-timeline-20261231/verify.py`
to check the recorded request, GPU lease and 255 ordinary decode intervals.
With the original private export, add `--trace PATH/trace.sqlite` to
reconstruct every interval and verify allocation overlap. Overlap alone
does not establish how much time a change would save.

For the subsequent 35B single-token workspace trial run
`python3 -IB docs/evidence/qwen4-35b-row-scratch-20261231/verify.py` in the
paired workspace. It keeps the original cleanup failure, the repaired
pilot and the combined 44K rejection separate. With a trusted local engine
clone containing the research commits, add `--check-sources ENGINE_ROOT`
and optionally `--ownership ENGINE_ROOT/.q4t-work/owner-check` to compile
the two ownership paths with g++-14 and a host stub in a new directory.

To inspect cold prefix saves on the qualified 35B binary, run
`python3 -IB docs/evidence/qwen4-35b-save-latency-20261231/verify.py`
in the paired workspace. The replay checks the original HTTP identities,
overlapping hash and write timing, and two estimates of worker time in
`pwrite`. It also verifies all bytes and both parts of the write time for
the rejected 44K staged-write trial. Add `--check-sources ENGINE_ROOT` to
check the candidate changes in a trusted clone with the research commits.

To replay the 35B prefill trial with 8 rows and 16 columns per thread,
run `python3 -IB docs/evidence/qwen4-35b-rect-tile-20261231/verify.py`
in the paired workspace. The offline check covers the HTTP decision,
tile indices, register counts and both output store paths. Pass
`--check-sources ENGINE_ROOT` for the retained Git revisions or
`--inspect CONTROL CANDIDATE` to compare the original binaries with cuobjdump.

To replay the single-token normalization trial, run
`python3 -IB docs/evidence/qwen4-35b-norm-read-20261231/verify.py`
in the paired workspace. The replay checks ordinary decode with MTP off,
including the slower first 4K request and the two kernels' load order.
Use `--check-sources ENGINE_ROOT` for retained Git revisions or
`--inspect CONTROL CANDIDATE` to inspect the original binaries with cuobjdump.

To check the grouped prefix write study, run
`python3 -IB docs/evidence/qwen4-35b-prefix-groups-20261231/verify.py`
in the paired workspace. It replays the no-MTP HTTP decision, reconstructs
the padded write boundaries and reports separate worker wall and CPU times
from two host fixtures. Add `--check-sources ENGINE_ROOT` to check the
retained research revisions.

To replay the completed-layer prefix transfers, run
`python3 -IB docs/evidence/qwen4-35b-prefix-waves-20261231/verify.py`
in the paired workspace. The offline check distinguishes the first chunk
from a continuation, verifies all 12 ordinary HTTP results and retains
both 44K rejections. The optional `--check-sources ENGINE_ROOT` also
needs the engine history for `main`, `codex/35b-prefix-waves`,
`codex/35b-norm-read` and `codex/35b-row-scratch` in the local repository.

Run `python3 -IB docs/evidence/qwen4-35b-prefix-area-20261231/verify.py`
in the paired workspace to check two ordinary HTTP pilots and the 16
projection cases at three depths. Both pilots missed their targets with
MTP disabled. Only the first build has separate model captures. Use
`--check-sources ENGINE_ROOT` with the history of `codex/35b-prefix-area`.
With retained binaries and CUDA cuobjdump, `--programs DIR` also checks
the linked kernels. The offline checks require neither a GPU nor weights.

In the paired workspace, `tools/evalscope/run_acceptance.py` defaults to
8192 prefill tokens. For 35B performance or quality without speculation,
use `--qwen4-35b --max-prefill 4096` to exercise the smaller workspace.
The 4096 profile requires one explicit server report with matching requested
and effective capacities and a successful budget check before sending requests.
Compare timings only within the same capacity and client schedule.

Run `python3 -IB docs/evidence/qwen4-35b-repair-reuse-20270101/verify.py`
in the paired workspace to replay the ordinary 35B HTTP pilot, its stop
decision and the 48 BF16 comparisons. The 16K software trace covers the
previous study. It cannot establish a speedup. Offline replay needs no GPU.
Use `--check-sources ENGINE_ROOT` with the retained research commits and
`--programs DIR` on the original host for the logs, binaries, CUDA 13.3
cuobjdump, weight checks and trace export.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-prefill-handoff-20270101/verify.py` to check the two
35B prefill experiments. The verifier checks the shared memory layouts, the
standalone comparisons, both HTTP pilots, and the subsequent quality and
five-tier results with MTP off. It checks the first token on a cold request
separately from cache hits. Offline replay needs no model. Add
`--check-sources ENGINE_ROOT` with the retained research commits, or
`--programs DIR` on the original host with its binaries, logs, weight
records, unchanged shards and CUDA 13.3 cuobjdump.

Run `python3 -IB docs/evidence/qwen4-35b-hc-prefetch-20270101/verify.py`
in the paired workspace to replay both HC weight read trials. It checks
that MTP stayed off, distinguishes the single-row trial from the combined
prefill experiment, and verifies the CPU comparison, 11 retrievals and
five HTTP tiers. Use `--check-sources ENGINE_ROOT` with both research
histories available. The optional `--programs DIR` checks local binaries,
driver correction, captures and logs with CUDA 13.3 cuobjdump. It also
requires the original eight launch records, shard checks and unchanged
local model files. Portable replay pins the historical RadixArk revision
and its 45 captures without accessing weights.

Run `python3 -IB docs/evidence/qwen4-35b-strict-cost-20270101/verify.py`
in the paired workspace to check the 16K strict projection breakdown,
ordinary decode and the isolated HC up trial. It preserves the missed
decode and 4K median gates and the short probe's monitoring limits.
Use `--check-sources ENGINE_ROOT` with the retained history. The optional
`--programs DIR` requires local binaries, logs, CUDA 13.3 cuobjdump and
the retained Nsight Systems SQLite export.

Run `python3 -IB docs/evidence/qwen4-35b-repair-rows-20270101/verify.py`
in the paired workspace to compare the 35B repair queues with three
non-speculative HTTP controls. It replays 45 fixtures and distinguishes
logical reads from physical traffic. The candidate missed the pilot gates.
Use `--check-sources ENGINE_ROOT` with the retained study commits or
`--programs DIR` with the full local study tree and CUDA 13.3 cuobjdump.

Run `python3 -IB docs/evidence/qwen4-35b-operand-order-20270101/verify.py`
in the paired workspace to reproduce the 35B ordered projection decision.
It compares six ordinary requests with their measured controls, including
cache waits and byte ranks, and checks static operand reuse. A successful
replay confirms the candidate missed the pilot gates. Use
`--check-sources ENGINE_ROOT` with the retained study commit or
`--programs DIR` with the original binaries and CUDA 13.3 cuobjdump.

Run `python3 -IB docs/evidence/qwen4-35b-ordered-prefix-20270101/verify.py`
in the paired workspace to replay the non-speculative 35B study. It
checks ordinary decode, the CPU comparison, 11 retrievals, all five
HTTP tiers and the 490 staged KV blocks. It keeps aligned storage,
logical charges and end-to-end latency separate. Use
`--check-sources ENGINE_ROOT` for the measured and corrected commits
and `--programs DIR` to compare the retained binaries byte for byte
outside the protocol digest and GNU build ID.

Run `python3 -IB docs/evidence/qwen4-35b-screen-outputs-20270101/verify.py`
in the paired workspace to replay the 35B output projection experiment.
It checks the stop decision against two controls with speculation disabled,
40 projection cases and 150 matrices from one 4K request. The four and
seven column batch counts use the same selection masks. Only the seven
column version was timed in this trial. The pilot missed the improvement
required over the preceding experiment, so testing stopped after diagnostics.
Use `--check-sources ENGINE_ROOT` for research commits and `--programs DIR`
for retained local binaries.

Run `python3 -IB docs/evidence/qwen4-35b-screen-inputs-20270101/verify.py`
in the paired workspace to check the ordinary 35B prefill experiment for
attention queries and gates and the shared expert input. The replay keeps
the strict and previous research comparisons separate. It checks the new
matrix widths, 30 projection cases, all 110 matrices in one 4K request,
model outputs, retrieval answers and HTTP timing gates. First token,
time per decoded token and total latency are compared with the previous
experiment and the same non-speculative vLLM run. These samples do
not establish equivalence on arbitrary inputs. Use `--check-sources ENGINE_ROOT`
for research history and `--programs DIR` with the retained local files.

Run `python3 -IB docs/evidence/qwen4-35b-gdn-panels-20270101/verify.py`
in the paired workspace to check the ordinary 35B GDN scheduling trial.
Both cold-start gains missed the 2% incremental gate and both first requests
took longer. The preceding trace ends with an owned GPU context in its
last sample. Only the diagnostic accepts this observation. The timed trial
and projection probe require idle boundaries. Add `--check-sources ENGINE_ROOT`
for the research history or `--programs DIR` for the retained programs and trace.

Run `python3 -IB docs/evidence/qwen4-35b-bf16-prefix-20270101/verify.py`
in the paired workspace to check the 35B lossless storage experiment.
The replay checks physical writes separately from the logical cache charge.
It covers literal fallback, corruption, ordinary HTTP latency, quality and
the original 44K save limit. Optional `--check-sources ENGINE_ROOT` uses
the research history. Use `--programs DIR` with the retained local files.

Run `python3 -IB docs/evidence/qwen4-35b-first-prefix-20270101/verify.py`
in the paired workspace to replay the first-chunk prefix study. Check
layer events, incomplete cache writes, ordinary HTTP timings and strict
4K projection results on a fixed input. Use `--check-sources ENGINE_ROOT`
with the research history or `--programs DIR` with retained local binaries.

Run `python3 -IB docs/evidence/qwen4-35b-pair-feed-20270101/verify.py`
in the paired workspace to replay ordinary HTTP timings and the separate
strict 4K check of 60 GDN projections. This checks a fixed input and
cannot establish equivalence on other inputs. Use `--check-sources ENGINE_ROOT`
with the research history or `--programs DIR` with retained local binaries.

Run `python3 -IB docs/evidence/qwen4-35b-conv-window-20270101/verify.py`
in the paired workspace to check the ordinary eight-row convolution study.
The replay checks input history, tail tiles, state, HTTP timings, and resource
limits. Add `--check-sources ENGINE_ROOT` with the convolution, HC and GDN
research history, or `--programs DIR` for the retained local binaries.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-hc-feed-20270101/verify.py`
to replay the ordinary single-row hyperconnection study and the combined
30-layer GDN layout. The checker separates the two pilots and rejects
speculation in either the requested or the effective server mode. For
source checks, add `--check-sources ENGINE_ROOT` with the history of
`codex/35b-hc-feed` and `codex/35b-decode-capacity`. Use `--programs DIR`
for the retained local programs.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-gdn-pair-20270101/verify.py`
to check the non-speculative QKV/Z pilot and its two ordered projections.
The replay retains both 4K misses and all cache waits. The finite sample
does not prove general numerical equivalence. With the research history
of `codex/35b-gdn-pair-screen` and `codex/35b-decode-capacity`, add
`--check-sources ENGINE_ROOT`. Use `--programs DIR` for local binaries.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-known-rows-20270101/verify.py`
to replay the non-speculative GDN study. It checks prompt boundaries, the
observed device comparisons, retrieval, 200K index staging and five HTTP tiers.
For source checks, use `--check-sources ENGINE_ROOT` with the history of
`codex/35b-gdn-known-rows` and `codex/35b-decode-capacity`.
Use `--programs DIR` to verify the retained local artifacts.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-compact-rows-20261231/verify.py`
to check the compact prefill pilot, including all six completions and
the 1K cold first-token miss. The 200K block counts are projections.
Use `--check-sources ENGINE_ROOT` with the history of `codex/35b-compact-rows`
and `codex/35b-decode-capacity`, or `--programs DIR` with the retained binaries.

In the paired workspace, run
`python3 -IB docs/evidence/qwen4-35b-view-capacity-20261231/verify.py`
to replay the 16-, 26- and 30-layer GDN comparisons without loading the model.
Use `--check-sources ENGINE_ROOT` with the history of `codex/35b-decode-capacity`
or `--programs DIR` with the retained programs. The checker separates the
short pilots from the five-tier comparison and verifies the 4096-token
prefix boundary, the saved bytes and the two long-context restores.

Run `python3 -IB docs/evidence/qwen4-35b-wide-repair-20261231/verify.py`
in the paired workspace to replay the 35B prefill pilot and its stop decision.
The checker compares the two repair layouts using the recorded counts of
selected outputs. These counts measure logical reads only.

Run `python3 -IB docs/evidence/qwen4-35b-read-deadline-20261231/verify.py`
in the paired workspace to check the original timeout misdiagnosis and
the corrected storage contract. The replay uses only saved host observations.

Run `python3 -IB docs/evidence/qwen4-35b-read-overlap-20261231/verify.py`
in the paired workspace to check ordinary 35B attention and shared KV reads.
The replay separates the 200K pilot from the ordered five-tier run and checks
both cache hits, the cold request, and the host fault cases. Use
`--check-sources ENGINE_ROOT` with the candidate history and `--programs DIR`
with retained binaries. The replay needs no GPU or weights.

Run `python3 -IB docs/evidence/qwen4-35b-restore-waits-20261231/verify.py`
in the paired workspace for the 44K and 200K host restore measurements.
The checker matches each direct read to its enclosing cache call. Copies
target host buffers, so these measurements cannot establish GPU latency.

Run `python3 -IB docs/evidence/qwen4-35b-qsa-order-20261231/verify.py`
in the paired workspace to check the ordinary 35B attention trials, including
the first time-to-first-token regression, the failed diagnostic driver
and the 200K stop after two slower prefix restores. The optional
`--trace SQLITE` rebuilds the timeline from the retained local Nsight export.
Use `--check-sources ENGINE_ROOT` and `--programs DIR` for the retained
commits and executables. These offline checks need no GPU or weights.

Run `python3 -IB docs/evidence/qwen4-35b-split-mask-20261231/verify.py`
in the paired workspace to replay both ordinary 35B projection pilots,
the 16 differential fixtures, the diagnostic counts and the 44K stop.
Use `--check-sources ENGINE_ROOT` for the two retained study commits.
Use `--programs DIR` with the preserved local binaries to verify their
identities and compare the loadable segments of the strict rebuild.

Run `python3 -IB docs/evidence/qwen4-35b-row-pair-20261231/verify.py`
in the paired workspace to replay the ordinary 35B row and index trial
with the original cache. The optional `--check-sources ENGINE_ROOT` compares
the row-pair, norm-read and short-index commits listed in the engine report.

Run `python3 -IB docs/evidence/qwen4-35b-prefix-panel-20261231/verify.py`
in the paired workspace to check ordinary 35B prefill with shared weight
slices. It compares HTTP outcomes, differential probes and logical reads,
including partial tiles and uneven repair counts. The optional
`--check-sources ENGINE_ROOT` requires the `codex/35b-prefix-panel` history.

Run `python3 -IB docs/evidence/qwen4-35b-prefix-slot-20261231/verify.py`
in the paired workspace to replay the isolated 35B prefix transport trial.
It checks the exact writes, host isolation cases and ordinary 44K rejection.
The optional `--check-sources ENGINE_ROOT` also needs the history of
`codex/35b-prefix-slot` and the live-key controls below.

Run `python3 -IB docs/evidence/qwen4-35b-live-keys-20261231/verify.py`
in the paired workspace to check shared 35B prefix snapshots, numerical
and retrieval results, and all five HTTP tiers with speculation disabled.
The 44K save time exceeded the limit. The checker replays the original
decision offline. For an additional source check, use `--check-sources
ENGINE_ROOT` with the history of `codex/35b-live-keys` and its controls.

Run `python3 -IB docs/evidence/qwen4-35b-prefix-waits-20261231/verify.py`
in the paired workspace to replay four host runs of the 35B prefix worker.
It checks all 564 initial writes and overwrites, the digest and restore
results, and concurrent disk activity. Whole-drive counters cannot identify
the owner of an I/O request. Replay requires no GPU, weights or disk probe.

For the 35B short-context indexer, run
`python3 -IB docs/evidence/qwen4-35b-short-index-20261231/verify.py`
in the paired workspace. It checks the dense and sparse selection boundaries,
the four-head mapping and the ordinary HTTP decision including cold prefix
saves. The optional `--check-sources ENGINE_ROOT` needs the engine history
of `codex/35b-short-index`. The CPU mapping check alone cannot certify GPU
scores.

To check that diagnostic CUDA events are released after an interrupted
forward pass, run
`python3 -IB docs/evidence/qwen4-35b-forward-timing-20261231/verify.py`
in the paired workspace. It replays the host failure tests and the diagnostic
records from one ordinary Thor HTTP request. It needs no GPU.

To verify the 35B GDN input views used during ordinary decoding, run
`python3 -IB docs/evidence/qwen4-35b-gdn-shadow-20261231/verify.py`
in the paired workspace. It checks the workspace limit, lossless BF16
encoding, order of accumulation, single-slot reuse and the HTTP results
with speculation disabled. Add `--check-sources ENGINE_ROOT` to reconstruct
the measured comparison and capture probes from the retained Git commits.
Neither command loads the model.

To replay the 35B full-vocabulary projection trial, run
`python3 -IB docs/evidence/qwen4-35b-vocab-planes-20261231/verify.py`
in the paired workspace. It checks the compressed and dense group addresses,
channel order, effective decode mode, HTTP gates and instruction records.
With the measured commits add `--check-sources ENGINE_ROOT`. With CUDA 13.3
and the two retained programs at `DIR/{burst,vocabplanes}-program/q4t`,
add `--programs DIR` to repeat the static disassembly.

To replay the ordinary 35B GDN input layout experiment, run
`python3 -IB docs/evidence/qwen4-35b-gdn-stripe-20261231/verify.py`
in the paired workspace. It checks the eight-row QKV and Z mapping,
the ordered recurrence and the six HTTP requests with speculation off.
Use `--check-sources ENGINE_ROOT` with the two research commits or
`--programs DIR` with CUDA 13.3 and the measured `DIR/gdnstripe-program/q4t`
to check source or kernel identities. The 1K trial missed two gates.

Run `python3 -IB docs/evidence/qwen4-35b-hc-split-20261231/verify.py`
in the paired workspace to audit the ordered 35B hyperconnection trial.
It verifies down and injection output ownership, shared operands, ordinary
HTTP gates and the two timing samples. With the retained research commits
add `--check-sources ENGINE_ROOT`. With `DIR/hcsplit-program/q4t` and
CUDA 13.3 add `--programs DIR` to check compiled kernel resource use.

To replay the 35B GDN column permutation trial, run
`python3 -IB docs/evidence/qwen4-35b-gdn-xor-20261231/verify.py` in
the paired workspace. It checks the reduction order, correction lanes,
state mapping and ordinary HTTP results. Use `--check-sources ENGINE_ROOT`
with the research commits or `--programs DIR` with the retained
`burst-program`, `gdnscan-program` and `gdnxor-program` directories to
verify the sources or repeat the static disassembly.

To replay the 35B shared operand experiment, run
`python3 -IB docs/evidence/qwen4-35b-prefix-plane-20261231/verify.py`
in the paired workspace. It checks the ordinary HTTP pilot and the nine
operator cases. Shared byte and barrier counts model the correction loop
in source code. They do not measure device traffic. Optional checks use
`--check-sources ENGINE_ROOT` with the research commit and `--programs DIR`
with the retained `peakplane-program` subdirectory.

To replay the 35B single-row hyperconnection prefetch trial, run
`python3 -IB docs/evidence/qwen4-35b-hc-stage-20261231/verify.py` in
the matching workspace. It recomputes instrumented timings separately
from the HTTP decision with speculation disabled. Add `--check-sources ENGINE_ROOT`
with the research commit or `--programs DIR` with `cuobjdump` and the retained
`burst-program` and `hcstage-program` directories. No GPU is needed.

To replay the ordinary 35B correction queue trial, run
`python3 -IB docs/evidence/qwen4-35b-prefix-queue-20261231/verify.py`
in the matching workspace. It verifies the original 1K output failure,
the corrected HTTP pilot, three leases and nine operator cases. Logical
pass counts come from per-tile selections. Add `--check-sources ENGINE_ROOT`
with both research commits or `--programs DIR` with the retained
`peakqueue-program` and `peakfixed-program` directories. No GPU is needed.

To replay the ordinary 35B partial-sum peak trial, run
`python3 -IB docs/evidence/qwen4-35b-prefix-peak-20261231/verify.py`
in the matching workspace. It checks the two leases, the HTTP decision,
nine operator cases, ordered cancellation ties and the short model capture.
Add `--check-sources ENGINE_ROOT` with the research commit present or
`--programs DIR` to hash the three retained files in `DIR/peakguard-program`.
Passing these finite numerical checks does not establish general equivalence.

To replay the ordinary 35B HC down projection and GDN restore trial, run
`python3 -IB docs/evidence/qwen4-35b-gdn-mix-20261231/verify.py` in the
matching workspace. It checks HTTP, the lease, block coverage and workspace
separation for 128 to 8,192 rows. Add `--check-sources ENGINE_ROOT` with the
research commits available, or `--programs DIR` with CUDA 13.3 `cuobjdump`
and `DIR/gdnmix-program/q4t`. The offline checks cannot establish actual
block overlap or numerical equivalence.

To verify the 35B GDN direct prefill reads, run
`python3 -IB docs/evidence/qwen4-35b-gdn-direct-20261231/verify.py`
in the matching workspace. It checks the six ordinary HTTP pairs, resource
accounting, the recorded decision and a CPU reconstruction of the tile
indices. Add `--check-sources ENGINE_ROOT` with the three research commits
available. With CUDA 13.3 `cuobjdump` and the retained binary at
`DIR/gdndirect-program/q4t`, add `--programs DIR` to compare static code.
This does not run the GPU kernel or qualify its numerical output.

To verify the GDN recurrence experiment, run
`python3 -IB docs/evidence/qwen4-35b-gdn-scan-20261231/verify.py`
in the matching workspace. It checks both HTTP tiers, including the
uncached first token, decode, completion time, lease and original storage
counts. Use `--check-sources ENGINE_ROOT` with both research commits.
With CUDA 13.3 `cuobjdump` and the retained programs, pass `--programs DIR`
to check the loop instructions. The directory must contain
`gdn-scan-parent/q4t`, `gdnstore-program/q4t` and `gdnscan-program/q4t`.
These static counts do not measure execution time.

To replay the 35B GDN storage trial with speculation disabled, run
`python3 -IB docs/evidence/qwen4-35b-gdn-store-20261231/verify.py`
in the matching workspace. It checks the logical byte count against the
startup report, the GPU lease, the six HTTP responses and the latency and
throughput gates. Add `--check-sources ENGINE_ROOT` to check research commit
`43629986280aa292c0fbd36a04c826ee57f66dd6` against its parent.
With NumPy and the original local RadixArk weights, `--model-dir DIR`
recounts the BF16 groups read-only on the CPU. This checks layout counts
only. Numerical equivalence requires a separate test.

To verify the ordinary 35B expert routing and activation packing trial,
run `python3 -IB docs/evidence/qwen4-35b-route-pack-20261231/verify.py`
in the matching workspace. This offline replay checks the HTTP pilot,
actual mode, cache, GPU lease and decision for each input length. Add
`--check-sources ENGINE_ROOT` to check the research commit
`7445329774d1485084c82d2becf260147571978b` against its base.

To replay the two four-row 35B prefill pilots, run
`python3 -IB docs/evidence/qwen4-35b-quadstage-20261231/verify.py`
in the matching workspace. It checks speculation was disabled, compares
each HTTP request with the strict control and reconstructs both rejections.
Pass `--check-sources ENGINE_ROOT` with the research branches available to
check projection sources. With the three retained programs and CUDA
`cuobjdump`, `--programs DIRECTORY` also verifies the kernel instructions
and resources in `DIRECTORY/{burst,regquad,asyncquad}-program/q4t`. All
checks run offline.

To review 35B prefix checksums and cold-start latency, run
`python3 -IB docs/evidence/qwen4-35b-prefix-burst-20261231/verify.py`
in the matching workspace. The offline check reconstructs the strict
program's cache worker samples for two request orders, verifies ordinary
HTTP with speculation disabled and checks the candidate against the
predeclared criteria. Add `--check-sources ENGINE_ROOT` to verify the
diagnostic sources using engine commit
`66a04789c0442a8994dd20195a5697b114c0dcff` and the strict control.

To replay the ordinary 35B layer-save experiment, run
`python3 -IB docs/evidence/qwen4-35b-layer-save-20261231/verify.py`
in the paired workspace. It checks the two HTTP pilots, the state copied
before committing the last eight layers, host cancellation and recovery records,
numerical results and the full five-tier decision. The save time includes
the final wait. Add `--check-sources ENGINE_ROOT` to check the probe sources
with engine commit `b44e19f92d60574ca99e730f0267a32d1eb3743e`
and the strict control available locally. Both checks run offline.

For the paired projection study, run
`python3 -IB docs/evidence/qwen4-35b-projection-store-20261231/verify.py`
in its matching workspace. The offline replay compares ordinary inference
against both a historical control and a second launch under the same
GPU lease. It includes the entire cache save in time to first token.
Add `--check-sources ENGINE_ROOT` to verify the diagnostic sources from
the engine's Git history. This requires the measured research commit
`b132887a8951547f133b8780146bb686c13735cb` and the strict baseline.

For the ordered prefill study, run
`python3 -IB docs/evidence/qwen4-35b-quad-20261230/verify.py` in the
matching paired workspace. The replay checks the stopped lookahead trial,
the four-value reads, the direct numeric comparisons and the original
61 host checks. It compares the first uncached request at every length
separately from cache hits and reports the same-device vLLM result separately
from the improvement over the previous engine.

The paired 35B MTP3 performance runner verifies each request separately.
If a streaming request commits one ordinary target token before speculation,
the lead position must equal the prompt length plus one and the final
histogram must confirm it. With phase timing enabled, every step must also
fall between these two records. The record reports `plain_lead` and `lead_position`
only for that case. `plain_tail` still counts the final one to four tokens.

### Verify Flash NVFP4 compatibility

In the paired workspace for [engine #1719](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1719),
run `python3 -IB docs/evidence/flash-nvfp4-20261229/verify.py`.
It checks recorded CPU tests, Thor leases, ordinary and speculative decoding,
the tool round trip, streaming completion and resource release for the two
checkpoint layouts. The offline check needs no GPU or model files.

### Check model relocation and recovery

In the paired workspace for [engine #1723](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1723),
run `python3 -IB docs/evidence/managed-model-binding-20261229/verify.py`.
The offline check recomputes the model identity from the recorded file digests,
checks both program selections and the recovery ledger across the move and
return, and checks the Thor lease and Chat results before and after an isolated
model failure. It neither approves a location nor registers a release.

For a fresh Live trial, pass the native preflight record as `measured_model`
to `tools.serve_live.profile_acceptance.prepare_profiles`. The fixture checks
the selected directory, metadata and local file identities. The native packager
must still verify the full checkpoint. Legacy trials keep their sidecar checks.

In the paired engine revision, run
`python3 -IB docs/evidence/nvfp4-managed-20261229/verify.py` to check
the standard NVFP4 package evidence. The separate
`docs/evidence/nvfp4-device-20261229/verify.py` needs the later device
receipt. Both operate on redacted records. They cannot authorize a package
or establish what is running now.

### Check the CPU contract build

In the paired workspace, run
`python3 -B -m unittest tools.serve_protocol.test_build_probe` with CMake 3.25
or later. This checks script and project generation, the METEOR compile
option and rejection of an altered test corpus. The engine's change selector
runs it for edits to `cmake/ChatProtocolIdentity.cmake`.
For [engine #1710](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1710),
use `python3 -IB docs/evidence/serve-cpu-contract-20261228/verify.py` to
check the saved CPU results. Neither command loads a model.

### Compare release inputs across repositories

Use a clean, trusted tools checkout with the pinned history and a full engine
clone. From the tools root, set `engine` to the engine root. Set `base` and
`candidate` to the full IDs of the actual engine revisions. The base must be
an ancestor of the candidate. Do not use the detached qualification commits.

```sh
python3 -IB tools/engine_evidence.py --engine "$engine" \
  --since-commit "$base" --source-commit "$candidate" --discover-receipts --impact
```

The reader compares Git objects offline and never runs a historical verifier.
`source_commit` and each receipt's `commit` identify the engine revisions.
`tools_by_engine_commit` records each corresponding tools revision, with
`null` for pre-split history. `reader_revision` identifies this checkout.
Only equal bytes and modes count as unchanged after a move. Both workflow pins
must agree. Restore missing history before retrying. Matching inputs alone
cannot qualify an artifact or authorize a deployment.

## Check a lost write before doing anything else

Stop automatic retries and redirects. Retain the original account, request,
resource ID, operation key, parent, selectors and checkpoint locally. Use **path
templates** here. Never pass credentials or real IDs. The lookup needs just
Python 3.11+ and [three public reference tables](tools/recovery_index) beside
[recovery.py](tools/recovery.py). It performs no network, SDK or Git operations.

```bash
python3 -ISB tools/recovery.py --summary
python3 -ISB tools/recovery.py --method DELETE --path '/responses/{response_id}?beta=true' --sdk node-6.34.0
python3 -ISB tools/recovery.py --method POST --path '/v1/evals/{eval_id}/runs/{run_id}/cancel' --sdk python-2.8.1
```

Use the exact version from `--summary`. Only the HTTP verb's case and the
leading `/v1` are optional variations. `--guide` lists 120 first-send
combinations. `--dump` includes all 1,434 rows, including those with no
observations. These reference tables preserve the
[rev794 declaration, recovery and error indexes](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/f43b9b1432edb6f5e5a5962078ab4ccb4593d7bd/docs/evidence/serve-loss-read-index-20261222)
and the [first-send guide](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/f43b9b1432edb6f5e5a5962078ab4ccb4593d7bd/docs/evidence/serve-compute-selectors-20261221/guide.csv).
The 9,150 observations mix offline and device sources. Check `declaration`,
`observed_access` and `sources` separately. `newer_*` fields point to later
evidence. Check the actual deployment before using a later capability.

`read_after_loss.sdk_access` describes the GET method exposed by the SDK.
Look up `read_after_loss.target` with `GET` and the same SDK to see
`contract.observed_access` across the GET records. For the Evals example
the business method is `resource` and the paired reads used `sdk_get`.
`paired_observations` counts the relevant reads across access paths.
`total_get_observations` also includes unrelated uses of that GET.
If you need current state, make one explicit read with the original client.

* After a lost reply, `read_after_loss` points only to an explicit GET for
  **current state**. For beta deletion, keep `?beta=true`. Even a 404 cannot
  establish which write took effect. For cancellations check the original
  job and the exact status spelling. Search activity cannot reconstruct the
  page and another search can extend retention. A null field supplies no
  recommendation. Keep uncertain operations pending and never resend on the
  strength of a lookup.
* Before the **first** send, use `first_send.direct_first_send` in the same
  tools source checkout. Choose one Python function (sync or async) or the
  Node export. The 19 single-attempt methods plus beta deletion give 20
  methods. For compact and input counting set `beta` separately from the
  multi-agent header option (`multi_agent` or `multiAgent`). Use the original
  full target for deletion. Keep in-flight operations on their original clients.
* Real clients require the corresponding SDK. Typed Python compact and
  program readers use Pydantic 2. Use Node 22+ with JSON source context.
  The [MIT client sources](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/tools)
  include updated Python readers that freeze defaults exposed by an SDK
  adapter on its first request copy. Keep the same tenant, project and
  transport throughout an operation. The engine retains the original replays.

## Batch results and Evals

Use a trusted checkout of this repository. Run `sha256sum -c batch-evals.sha256`
from the root to check the license and 17 source files before importing
anything. Install these modules from source. Their shared `write_client`
files also ship in the tool continuation and project title packages.
Use Python 3.11+ with Pydantic 2 and the OpenAI SDK or Node 22+ with the
corresponding SDK. See [tested versions and checks](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/445546faedf9783c286b8d0be704cd6955ead91b/docs/evidence/serve-client-dependencies-20261228/clients.json).

* In `tools/serve_responses/batch_results`, call `read_batch_results` or
  `readBatchResults` with the original request, job ID, input bytes, trusted
  input and file hashes, and a byte limit. Publish the index only after
  all downloads and rows pass. Treat returned tool calls as data.
* In `tools/serve_responses/eval_client`, use `checked_eval_reads(client)`
  for Python SDK reads or `readEvalResource` and `iterEvalPages` for Node.
  Keep the original client open across pages. To check a lost write, require
  `evals.write_receipts` and supply the original full target including `/v1`,
  request and key to `recover_eval_write`, `recover_eval_write_async` or
  `recoverEvalWrite`. If the lookup fails, stop and reconcile the operation.
  Never repeat a create to discover whether it succeeded.

See the synthetic [Python](tests/direct/test_jobs.py) and
[Node](tests/direct/test_jobs.mjs) examples. Use the
[tools revision before Batch and Evals were added](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/a3deb78f2f8267d0f9c20cf7c2f3610ecd827062)
for its four original archives. Older Batch and Evals operations can use
their original [engine sources](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7a1b33fb4bc299d78965b74cf8f14854dd73e0c8/tools/serve_responses)
when issued from that revision. Keep shared headers unchanged.

## Chat and Responses clients

Build all four client archives from this repository. The single-turn reader
still matches the [engine handoff](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/docs/evidence/serve-poll-recovery-20261228/README.md).
The server runs independently of these application clients. Start from a trusted,
clean Git checkout. A shallow clone works. Packaging on Linux uses Python 3.11
or later, Git with `archive --mtime` and GNU gzip. It needs no engine, model,
running service or installed OpenAI SDK.

| Package | Select with | Files | SHA-256 prefix |
|---|---|---:|---|
| Single-turn Chat and Responses readers | Default | 8 | `1840fc20adff` |
| Responses tool continuation and write recovery | `--tool-followup` | 10 | `b739ae8e07c1` |
| Both sets plus project title and citation checks | `--project-title` | 16 | `f951bce1f65f` |
| Recoverable two-turn release lookup | `--release-lookup` | 14 | `2f47a14b398c` |

For ordinary and beta Responses input pages, save the cursor only after
`read_response_input_page`, its async variant or `readResponseInputPage`
returns the complete page. The two packages containing `write_client` check
visible call IDs and program parent IDs up to 256 UTF-8 bytes. Computer IDs
use 1–128 ASCII letters, digits, hyphens or underscores. Server tool search
requires a null ID. Client search requires a nonempty ID. An omitted function
result selector stays omitted. Conversation archives retain their own limits.
On failure, keep the previous cursor and inspect the original data before
reading again. A single page cannot establish a cross-page relationship.

When an SDK JSON lookup raises `ResponsePending`, keep the response ID and
pass the verified notice as `pending` on the next read, explicit cancellation
or stream recovery. Preserve the tenant, selectors, original request and
tool records. A bare ID cannot establish which model, timestamp and output
limit you saw earlier. After an interrupted cancellation, read the known ID
before deciding how to proceed.

Use [the polling examples](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/docs/SDK_METHOD_COMPATIBILITY.md#从后台轮询恢复同一条响应) to save and restore a `q4t_rp1`
checkpoint with a private key and operation scope. Keep the most recent
verified checkpoint with the tool journal. It has no SSE position.
Keep the original JSON when switching between Python and Node. Rounding a number can invalidate the receipt.
The [previous client](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/82acfb5e127a138f350c57f1336c2d7910165edf) can resume `q4t_rc6` stream checkpoints.
It cannot read `q4t_rp1`. Keep the issuing version for unfinished work.

Responses readers retain the effective `max_output_tokens`, even when omitted
or null in the request. A progress notification may omit it. A full terminal
must retain the accepted value. On conflict keep the last verified position
and execution records, and hold tool dispatch. Keep the original request intact.
Checkpoints issued after observing the limit use `q4t_rc6`. Earlier formats
and numeric positions alone cannot establish a past limit. The
[version before output limits were tracked](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/bae8d9e84b71f2eaf7dd7be13a6affd20425c161)
cannot open this format. Keep the issuing version for existing operations.
A standalone JSON read without a prior record cannot detect a change in
the service-selected limit. A verified fallback GET for the same ID can
establish that limit without advancing the stream position. A rejected
lookup leaves the checkpoint unchanged.

Responses readers check usage before returning tools, reporting a pending
operation or advancing the cursor. Keep `tool_usage` out of the original
request. When present, the report carries separate search and image counts.
Full replay must match the observed terminal. An absent report leaves usage
unknown. Visible search actions cannot establish a bill. The
[version preceding usage checks](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/4e235834a3dfdb3b0b47ab2ed151dce685b052fc)
supports `q4t_rc5` but skips hosted usage
checks and can miss inconsistent model usage before polling.

Before releasing tools or advancing a cursor, Responses readers check
the visible sources and order of `input_transformations` across events.
Keep this output field out of the original request. An MCP approval decision
starts a user turn. A child reply consumed by a pending `wait_agent` stays
in the same turn. Before returning a polling ID, the reader also checks
queued and in-progress JSON receipts against the original history.
Keep the complete template, referenced items and known
history to verify the source. A previous ID alone
cannot establish hidden history. rev798 and older queues can omit this field.
For a foreground JSON creation, read the journal from the beginning over
SSE and resume with a verified cursor. To retrieve background jobs over
SSE, create them with `stream=true`. Otherwise use JSON. Keep the original
request and key. These readers accept earlier checkpoints. Without an observed limit, they issue
`q4t_rc5` for a turn receipt or a full `current_turn` snapshot, even if
the field is absent. The
[version preceding this checkpoint](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/ce0a36975a4bdda2fdf4df189e8729ec77506764)
cannot open it. Keep the issuing version for unfinished operations.

Responses readers validate the original `background_options` before tool
handoff or recovery. Keep the full request, key and checkpoint. Both `2h`
and `8h` require standard, nonstreaming background work. A continuation ID
adds no history. Send these options only to a supporting server. rev798 does
not accept them. Keep the [earlier distribution](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/2b6b2e8aa74288f4236af211ec721a6f44cff243)
and state only for operations that used that version.

The ten-file package excludes Chat helpers. Choose a package with Chat helpers
for stored Chat operations. Keep the whole package and
its paths together. The files include Python modules, Node ES modules and
Responses TypeScript declarations. Follow the
[recovery rules for this revision](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/docs/evidence/serve-poll-recovery-20261228/README.md#在途操作与回退)
when supplying a live SDK client.

```sh
python3 -IB tools/client_handoff.py --build
python3 -IB tools/client_handoff.py --tool-followup --build
python3 -IB tools/client_handoff.py --project-title --build
python3 -IB tools/client_handoff.py --release-lookup --build
```

Each command reports its archive path under `build/clients/<sha256>/`.
Set `archive` to the received file and `app` to a fresh, empty directory.
This example checks the default reader before extraction and verifies the
listed files afterwards. Repeat the same selection on both checks for another
package. Run in a stable directory without concurrent writers.

```sh
python3 -IB tools/client_handoff.py --check "$archive" &&
  tar -xzf "$archive" -C "$app" &&
  python3 -IB tools/client_handoff.py --check-files "$app"
```

[clients.json](clients.json) records the full digests, upstream source commit
and delivery receipts. The single-turn reader matches the
[original sources](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/tools)
byte for byte. The verifier adapts the
[engine packaging routines](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/tools/ci/client_handoff.py).
Keep the [MIT license](LICENSE) and embedded Unicode notices. A future update
must replace the matching sources and receipt together. Keep existing
operations on the issuing package with their original requests and checkpoints.
Restore the [previous tool continuation and project title packages](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/1ab1bbb6b32937f6650bbf9e52857e194510ab84)
from that commit when required. Check the digest against the issuing record
and verify IDs manually on old clients. Never replay a write to repair an installation.

### Recover a two-turn release lookup

New automatic Responses lookups use `responses-release-v7`. Chat lookups
continue to use `chat-release-v5`. For Responses, keep the complete private
directory, including `poll-key`, `call-poll-history` and `answer-poll-history`
as they appear. On resume the client checks the observations from each turn
before reading the project record or releasing the answer. If a check fails,
preserve the directory and verify the latest trusted copy. Do not recreate the
key or resend the request. An offline proof read leaves interrupted writes alone.
A complete rollback of the directory cannot be detected locally.

Older operations retain their original protections. The previous reader cannot
open v7. Keep the issuing package for operations in progress. The manual
workflow is unchanged. See the [Thor recovery checks](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/543453c6026473198faccc15336b8656d78f06b4/docs/evidence/serve-lookup-pending-20261228/README.md).

Use `--release-lookup` for **new** operations. The archive contains the Chat
and Responses readers and the project lookup clients. It excludes application
data, general task administration and the separate write and title helpers.
Use Linux with Python 3.11 or later on the client machine. The Node client
starts the included Python receipt worker over private pipes. No such worker
runs on the server.

1. Verify the archive, extract it into a new private application directory
   and check the files. Use the same checkout and `--release-lookup` for both
   checks. Keep the extracted directory at a stable absolute path.
2. Obtain an approved, public `issued.json` separately. Place it under
   `docs/evidence/<name>/issued.json` relative to that directory. Pin its
   exact relative path and a SHA-256 from a trusted handoff. Use
   `[A-Za-z0-9_-]+` for `<name>` and 64 lowercase hexadecimal digits for
   the digest. Preserve the original bytes. The reader expects the
   publication header, PASS status and
   revision on lines 4–6. The answer identifies that record. Check the live
   service separately if you need its current state.
3. Run the application from the extracted root with a private `.q4t-work/`
   or `build/` parent. Choose a fresh operation path below it and let the
   client create the directory. Use the matching SDK and the service's
   creation receipt capabilities as in the
   [Python and Node examples](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/docs/APPLICATION_SERVICE.md#客户端与恢复边界).
   The two lookup classes are in `tools/examples/response_project_receipt.py`
   and `tools/examples/js/response_project_receipt.mjs`.

Call `start` once. After an interruption use `resume` with the original
directory, identity, record, SDK settings, beta selector and answer format.
Pass capabilities for remote recovery. Omitting them only checks local proof.
If the outcome is unresolved, retain the entire directory and reconcile it
with the service before acting. Never recreate the operation or move an
in-flight lookup from another checkout. For this package, restore the same
archive from the original tools commit and retain the original data separately.

The four lookup and record modules match the upstream commit in
[clients.json](clients.json). The two files under `tools/project_tasks/`
retain the required private file and locking primitives and two error codes.
The manifest also records both upstream file digests before extraction.

For a new Responses operation, keep the complete original request. Each
image or file in a function or custom tool result needs one effective
source. A redacted URL alone cannot identify an image. The readers reject
invalid results before dispatch, lookup, cancellation or resume. Raw tool
text stays opaque. The same checks apply to references, prior responses,
conversation snapshots, sealed history and returned results. A posted
screenshot needs a source. A retained screenshot may already have its URL
hidden. If a stream contains conflicting sources or a finished tool
result omits `output`, the client keeps the last confirmed cursor and
stops without a fallback request. An `added` event marked `in_progress`
still permits a fallback lookup. The client checks the returned item
against the observed event and rejects changes to its contents.

For Responses, save the complete request and the matching prompt version.
Automatic compression turns on at two direct user images after prompt
expansion. Images from resolved history and tool results do not count.
Even with partial settings, two known images require a concrete mode in
the completed response.
When the reader observes a resolved compression mode, it checks that mode
on resume and saves it in `q4t_rc4`, `q4t_rc5` or `q4t_rc6` checkpoints. Older readers cannot
open these checkpoints.

A Responses streaming GET now carries an explicit
`stream_options.include_obfuscation` choice on both resume and full replay.
Omission leaves padding at the service default. Only use this option with
`stream: true`. Chat's `include_usage` is invalid here. Keep the original
JSON and check the seed, timeout and cancellation fields. Do not log
cancellation values.

To request speech, set `q4t_audio` to `{"format":"pcm16","voice":"Ryan"}`.
Python accepts it inside `extra_body`. Node takes it on the request.
A voice can also be an object with only an `id`. The service checks access.
Omit the option for text. An explicit `null` is invalid. Keep the original
request. Never deliver a tool or retry creation after a speech contract
error. A resumed stream can only verify the part it receives. To check
the entire recording, replay it from the original response ID.
A pending response cannot carry speech. Match resumed PCM at Base64
quartet boundaries. Reject text added after speech begins or a transcript
that differs from the retained answer, even after cancellation.

With the [older packages without speech checks](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/blob/6a73593abeea3ca2616de82ff7e024fa52c90b4d/clients.json),
verify speech options, audio event ownership, PCM framing and the transcript in the application. Keep unresolved
operations on their issuing client with the original keys and checkpoints.

## Project queries, journal inspection and Files

Use a trusted, fixed revision of this tools repository for these source
clients. Keep the checkout at a stable path. The four archives above have
separate file lists. Python 3.11+ on Linux is sufficient for Chat and journal
inspection. Files pagination uses the application's OpenAI SDK. No engine
installation or SDK download occurs on import.

### Inspect a Chat journal offline

The first two commands show the live clients' options without sending a
request. Set `run` to a private journal created by one of these clients.
The last command reads it without sending, executing tools or replaying a
request.

```sh
python3 -IB tools/examples/agent_tools_demo.py --help
python3 -IB tools/examples/project_query.py --help
python3 -IB tools/examples/tool_recovery.py --directory "$run"
```

Check the JSON `state`, even if the command exits successfully. A saved final
response still needs application validation. If a writer is active, wait.
For an unknown outcome, preserve the directory and reconcile it with the
original application. Automatic retry stays off. To save private details,
pass `--output` with a new path under `.q4t-work/` outside the journal.
Never move old operations between checkouts. Keep the issuing client, paths
and data together. Use the dedicated lookup package above to recover stored
two-turn release queries.

### Query approved project data

The two live commands accept `--base-url` and a fresh `--directory` under
`.q4t-work/`. Use a dedicated private checkout. Only place approved inputs
there. Keep application data and journals out of Git. In a dedicated clone,
add `/docs/` to `.git/info/exclude` before adding local inputs. Check that
no inputs are tracked and stage source files individually. The demo uses a fixed
sample. The project client also takes `--question` and reads Markdown and
JSON under `docs/` or `build/q4t.release.json` relative to the checkout.
It can send the question and matching excerpts to the selected service.
Verify the answer against the cited lines and source digests.
[Node project validators](tools/examples/js/project_profile.mjs) check argument
shape and size only. The application must authorize each source and perform
the bounded read.

Use the CLIs only with an authorized local service that accepts requests
without credentials. For authenticated project queries, supply a configured
`ChatClient` as `client=` to `tools.examples.project_query.run` and use its
matching endpoint. Keep credentials out of arguments and URLs. For Thor
development hold the [engine GPU lease](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md)
for the entire live validation. No command here starts a service.

### Query project records with the Node SDK

Use the source checkout for multi-round Chat queries over approved documents.
The [command](tools/serve_protocol/query_project.py) runs the Node SDK in a
child process. Python owns the journal and checks the recorded bytes and
all tool arguments before it reads any document. This path is separate
from the [two-turn release lookup](#recover-a-two-turn-release-lookup).
The four existing archives are unchanged.

Use Linux, Python 3.11+ and Node.js 22+ with JSON source context. Set
`sdk` to the trusted package directory (e.g. `/app/node_modules/openai`)
or the project root containing it (`/app`). The default SDK is 7.47.0.
For 6.34.0, pass
`--sdk-version 6.34.0`. No SDK is downloaded. Follow the data and access
rules above. Set `base` to your approved local service and use a new
journal path for each query.

```sh
run=.q4t-work/first-node-query
python3 -IB tools/serve_protocol/query_project.py --help
python3 -IB tools/serve_protocol/query_project.py \
  --sdk-directory "$sdk" --base-url "$base" --directory "$run" \
  --question 'Read docs/release.md and cite the lines giving the release number.'
python3 -IB tools/examples/tool_recovery.py --directory "$run"
```

The default response is streamed. Use `--no-stream` for JSON. Supply
`--protocol-sha256` to require an exact protocol digest. With the option
omitted, both readers still check the advertised protocol and capabilities.
For authenticated calls, construct `tools.serve_protocol.js_client.JsSdkClient`
with `api_key=` and, when needed, `ca_file=`. Pass it as `client=` and use
`client.base_url` in `tools.examples.project_query.run`. Keep secrets out of
the command line, questions and URLs.

A missing record is a tool result. An interrupted request can have an unknown
outcome even when the previous tool results are durable. Wait for the writer
to stop, then inspect the original journal offline. Do not resend a request
or rerun a tool based only on a missing terminal. Check every returned citation
and source hash before relying on an answer.

Adapted from the [MIT-licensed engine bridge and test fixtures](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/1376674513d5ca0f551d30a4dc91206e5d3e9f9a/tools/serve_protocol).
The [offline tests](tests/test_node_project.py) use an in-memory peer.
To run them with an installed SDK, set `Q4T_PROJECT_TEST_SDK` to its directory
and `Q4T_PROJECT_TEST_VERSION` to its exact version before running
`python3 -IB -m unittest discover -v -s tests -p test_node_project.py`.

### Read Files pages and convert legacy function declarations

| Task | Python | Node |
|---|---|---|
| Read checked Files pages | `iter_file_pages` or `iter_file_pages_async` from [files_client.py](tools/serve_responses/files_client.py) | `iterFilePages` from [files_client.mjs](tools/serve_responses/files_client.mjs) |
| Explicitly convert a Chat request | `migrate_legacy_functions` from [legacy_tools.py](tools/examples/legacy_tools.py) | `migrateLegacyFunctions` from [legacy_tools.mjs](tools/examples/js/legacy_tools.mjs) |

Use Node.js 22 or later with JSON reviver source text for Files timestamps
and `JSON.rawJSON` for exact numbers in legacy conversions. Supply a dedicated
SDK client without implicit filters. Save `last_id` only
after accepting the page. Stop at `has_more=false`. On interruption resume
with `after` set to the last confirmed cursor, the same identity, order and
purpose. Only a confirmed Files page reservation failure can shrink a rejected
page, at most five times. The Chat converters preserve conversation history
and leave the input untouched. Conversion sends no request.

These modules, tests and synthetic legacy vectors derive from
[the MIT engine sources at d19bdabb8](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/d19bdabb869be1f67c48c84fb5efa25a18f8e591).
The three Python commands resolve imports from this checkout in isolated
mode. Files and legacy conversion helpers match their original sources.

## Cache groups and visual queries

Use this source checkout for new operations. The five example files derive
from the [MIT engine examples](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/b0fe3e2355d64f2fb0e1f89a025fb53d4ca27b47/tools/examples).
They ship separately from the four archives. Start in the tools root on
Linux with Python 3.11 or later. Keep old operations in the original checkout
with their data. The new cache state includes a digest of each token sequence.

### Prepare an agent group offline

Set `MODEL_DIR` to a trusted, local Qwen3.8-Flash-Next tokenizer directory.
Install Transformers in the client environment (tested with 5.17.0). Use a
fresh private directory. Preparation reads tokenizer files locally, loads
no weights and sends no requests.

```sh
python3 -IB tools/examples/agent_cache_demo.py prepare \
  --model-dir "$MODEL_DIR" --boundary 8192 --directory .q4t-work/group
```

Use a separate directory for `--boundary 32768`. To send **five live requests**,
first configure the [matching cache and slot capacities](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/b0fe3e2355d64f2fb0e1f89a025fb53d4ca27b47/docs/AGENT_CACHE_INTEGRATION.md)
on a trusted service. Set `BASE_URL` to its origin. This demo uses a direct
endpoint without an API key.

```sh
python3 -IB tools/examples/agent_cache_demo.py run \
  --directory .q4t-work/group --base-url "$BASE_URL"
```

The client verifies the original prompts, tokens, shared prefix and capacities
again. It seeds one main session, sends three concurrent child requests and
continues the main session with all three results. It preserves raw text,
including output cut off at `length`. Check the finish reasons and actual
cached counts. Each reply must match the request and end with usage,
`[DONE]` and EOF. Keep the directory private. It contains cancellation tokens,
session data and responses. If interrupted, keep `run-started.json`, compare
the saved requests and responses with service records and resolve the outcome
before acting. Never resend the group to recover it.

### Query a media-enabled service

These commands **send media** to the configured service. Use approved files.
PNG and JPEG need only the standard library. For TLS, pass an HTTPS origin,
`--ca-file` for a private CA and `--api-key-file` when required. Supply a
regular key file owned by the current user, mode 0600, at most 4096 bytes.
The client checks the open file itself and needs no gateway installation.

```sh
python3 -IB tools/examples/vision_query.py --base-url "$BASE_URL" \
  --image "$IMAGE" --question 'Read the table.'
python3 -IB tools/examples/vision_query.py --base-url "$BASE_URL" \
  --video "$VIDEO" --frames 8 --question 'Which way does the object move?' \
  --schema-file tools/examples/vision_direction.schema.json --max-tokens 768
```

The query checks media capability, expanded preflight, input usage and a
complete answer. It uses SSE by default, supports `--no-stream` for JSON
and never retries. The default output budget is 256 tokens. The schema
enters both the prompt and output constraint. Check visual accuracy separately.

Local video requires OpenCV with FFmpeg in the same Python environment
(tested with 4.8.0). A CPU worker samples 2–32 frames with increasing timestamps
from a regular file of up to 128 MiB. Its default deadline is 30 seconds.
The explicit experimental `sample_video(..., backend="jetson")` path also needs
Pillow, PyGObject and Jetson GStreamer elements. Hardware decoding remains
unqualified. The query always uses CPU sampling. For development on the
engine device, follow its [exclusive lease rules](CONTRIBUTING.md).

## Offline checks

Use Python 3.11 or later. The default offline tests and numerical references use NumPy. Client tests also require Git, gzip and Node.js (tested with 24.18.0). Run from a clean checkout in an isolated environment.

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
The load test uses the loopback `/v1/chat/completions` HTTP interface.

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
