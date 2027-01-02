"""Replay the ordinary 35B 16K cost comparison without touching a GPU.

Use the public batch directory for aggregate checks. Providing both private
SQLite exports also reconstructs all activity groups from the measured
workers. Grid names, streams and layer order are specific to these exports.
No prompt, output text or private paths are required in public reports.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics

Q4T_SHA = "c35071a8d022b18aed55e6271fb45767c4e3a79588719c4503ca8c84e6fd86b2"
REFERENCE_SHA = "5a5a980948904560c4d50ab61e310e444df2bb1d20a533cb6ed14b6de7d74708"
PACKED_SHA = "a1c8a694ca99d704be8e6e585366504c68ea3f01aeefbc4573db0a7b37a91a17"
PACKED_TIMELINE_SHA = "900f298ae18e1952a16c35b6f20b0d4d7c666c3332e1d3a7c932dca0a37b6c49"
ORDER_SHA = "368bd86157a1cd97afe38ebbc054f5fe79f8daa4d401e75399958fabd66e2b92"
TIMELINE_SHA = "20d5a7ad86e2057c87bb244d7f4626d383566084e7b6b38759a65582c3441344"
EXCLUSIVE_SHA = "5344125631c5705e40fd336326b369b88ade619dfc74ee8929b490e5aa8ac208"
PARTS = {"first": (0, 1), "build": (1, 31), "steady": (31, 256)}
VOCAB = "nvjet_sm110_tst_128x8_64x12_2x1_v_bz_TNT"


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def open_trace(path, pid):
    rows = []
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as con:
        assert con.execute("pragma quick_check").fetchone() == ("ok",)
        for table in ("KERNEL", "MEMCPY", "MEMSET"):
            kernel = table == "KERNEL"
            sel = (
                "s.value,k.gridX,k.gridY,k.gridZ,k.graphId"
                if kernel
                else f"'{table}',0,0,0,null"
            )
            query = (
                "select k.start,k.end,"
                + sel
                + ",k.streamId,k.globalPid,k.deviceId,k.contextId "
                "from CUPTI_ACTIVITY_KIND_" + table + " k"
            )
            if kernel:
                query += " join StringIds s on s.id=k.shortName"
            for a, b, n, x, y, z, g, s, p, d, c in con.execute(query):
                assert ((p >> 24) & 0xFFFFFF, d, c) == (pid, 0, 1), (p, d, c)
                assert a < b
                rows.append((a, b, n, x, y, z, g or 0, s))
    return sorted(rows)


def project_tiles():
    for layer in range(40):
        if layer == 1:
            yield "ple", 64
            yield "ple", 16
        yield "hc.down", 2
        if layer % 4 == 3:
            for _ in range(3):
                yield "qsa.in", 4
            yield "qsa.out", 16
        else:
            yield "gdn.out", 16
        yield "hc.down", 2
        yield "moe.in", 2
        yield "moe.out", 16


def wide():
    for layer in range(40):
        if layer == 1:
            yield "ple", 256
            yield "ple", 64
        yield "hc.up", 256
        yield ("qsa.out" if layer % 4 == 3 else "gdn.out"), 64
        yield "hc.up", 256
    yield "hc.up", 256


def q4_group(rows, stage):
    """Split ProjectTile and ProjectWide in layer order, checking their grids.

    q4t uses four big chunks and handles the last input row separately.
    Names shared by several operators without a clear grid go to 'other'.
    """
    tiles = iter(list(project_tiles()) * 4 if stage == "first" else ())
    single = iter(wide())
    for a, b, n, x, y, z, g, s in rows:
        if n == "ProjectTile":
            tag, cy = next(tiles)
            assert (x, y, z) == (32, cy, 1)
        elif n == "ProjectWide":
            tag, cx = next(single)
            assert (x, y, z) == (cx, 1, 1)
        elif n in ("ProjectHcFeed", "ProjectHcRow", "ProjectHcInject"):
            tag = "hc.down"
        elif n in ("Up", "Norms", "SiluDivKernel", "ActivateRow35"):
            tag = "hc.up"
        elif n in (
            "Combine35",
            "MixGate35",
            "MixGateKernel",
            "NormRow35",
            "CombineWithGateKernel",
            "ApplyInjectGateKernel",
        ):
            tag = "hc.other"
        elif n in ("Screen", "Repair"):
            tag = {96: "gdn.in", 64: "qsa.in", 8: "moe.in"}[x]
        elif n == "Measure":
            tag = {16: "gdn.in", 12: "qsa.in", 5: "moe.in"}[(x + 1) // 1024]
        elif n in ("Input", "ProjectGdn"):
            tag = "gdn.in"
        elif n == "ProjectNarrow":
            tag = "gdn.in" if y == 1 else "qsa.in"
        elif n in ("ProjectQsa",):
            tag = "qsa.in"
        elif n in ("ProjectMoe",):
            tag = "moe.in"
        elif n == "ProjectRow":
            tag = "moe.out"
        elif n == "ProjectStored":
            tag = "vocab"
        elif n.startswith(("Gdn", "GatedDelta", "NormGate", "Conv1dUpdate", "CausalConv")):
            tag = "gdn.core"
        elif n.startswith(
            (
                "Qsa",
                "MergeChunk",
                "QKDeinterleave",
                "Indexer",
                "ShortTopk",
                "PartialRope",
                "WriteKV",
                "ExpandRun",
                "SparseAttention",
                "BuildCompressed",
                "InitRun",
                "WriteIndex",
                "OnePassScore",
                "DecodeSlice",
                "DecodeFinal",
                "Products",
                "Scores",
                "Finish",
            )
        ):
            tag = "qsa.core"
        elif n.startswith(
            (
                "nvjet_sm110_ootst",
                "MoE",
                "CombineGrouped",
                "RouterTopk",
                "SwiGLU",
                "GatherQuant",
                "PrepareMoE",
                "CombineMoE",
                "PlanPrefill",
                "BuildTokenLists",
                "BuildRowOfFlat",
            )
        ):
            tag = "moe.core"
        elif n.startswith(("Ple", "DepthwiseConv", "GatedValue", "ScaleBf16", "Fp8ToBf16")):
            tag = "ple"
        else:
            tag = "other"
        yield tag
    assert not list(tiles) and not list(single)


def window(start, end, rows, labels):
    """Account for nested and overlapping work once across all streams."""
    count = Counter()
    ns = Counter()
    idle = large = 0
    prior = start
    previous = start
    for (a, b, *_), tag in zip(rows, labels, strict=True):
        assert previous <= a < b <= end
        previous = a
        if tag == "vocab":
            assert b == end, "misplaced vocabulary anchor"
        count[tag] += 1
        ns[tag] += b - a
        idle += max(a - prior, 0)
        if a - prior > 10000:
            large += a - prior
        prior = max(b, prior)
    assert prior == end and count["vocab"] == 1
    return [end - start, end - start - idle, idle, large], ns, count


def split(rows, anchor, label, *, discarded=0, intervals=None):
    ends = [b for a, b, n, x, y, z, g, s in rows if anchor(n, x, y, z)]
    assert len(ends) == 256 + discarded, len(ends)
    ends = ends[discarded:]
    i = 0
    stats = []
    stages = defaultdict(list)
    for j, end in enumerate(ends):
        start = ends[j - 1] if j else rows[0][0]
        prev = i
        while i < len(rows) and rows[i][0] < end:
            i += 1
        stage = "first" if j == 0 else "build" if j <= 30 else "steady"
        items = rows[prev:i]
        labels = list(label(items, stage))
        span, ns, count = window(start, end, items, labels)
        # Independent subset union for the shared/routed expert comparison.
        edge = start
        unique = 0
        for (a, b, *_), tag in zip(items, labels, strict=True):
            if tag.startswith("moe."):
                unique += max(0, b - max(a, edge))
                edge = max(b, edge)
        if intervals is not None and stage in ("first", "steady"):
            intervals[stage].update(active_sets(start, end, items, labels))
        span.append(unique)
        stats.append(span)
        stages[stage].append((ns, count))
    values = {}
    for phase, entries in stages.items():
        totals = Counter()
        passes = Counter()
        for ns, counts in entries:
            totals.update(ns)
            passes.update(counts)
        values[phase] = {k: [passes[k], totals[k]] for k in sorted(totals)}
    return {"windows": stats, "stages": values, "after": Counter(r[2] for r in rows[i:])}


def ref_group(rows, stage):
    """Interpret SM110a grids for this exact build, not a general kernel ABI.

    The first five chunks use 3264 rows, the tail uses 64. The fused
    PLE projection shares a grid with the QSA input. Use the n-gram
    marker for the former. A graph launch processes a single decode row.
    """
    first = stage == "first"
    projected = 0
    prior = ""
    attn = ""
    graphs = Counter()
    for a, b, n, x, y, z, g, s in rows:
        if g:
            graphs[g] += 1
        if n.startswith("nvjet_sm110_tst_"):
            spec = n.removeprefix("nvjet_sm110_tst_")
            if x == 1940:
                assert n == VOCAB
                projected += 1
                tag = "vocab" if (not first or projected == 6) else "chunk.vocab"
            elif not first:
                assert g == 254
                if x == 96 and "splitK" in spec:
                    tag = attn + ".out"
                elif x == 96:
                    tag = "gdn.in"
                elif x == 40:
                    tag = "qsa.in"
                elif x == 128:
                    tag = "hc.up"
                elif x == 4 and "splitK" in spec:
                    tag = "gdn.in"
                elif x == 4:
                    tag = "moe.in"
                elif x == 16:
                    tag = "moe.out" if spec.startswith("128x8_") else "moe.in"
                elif x == 20:
                    tag = "hc.down" if "splitK" in spec else "ple"
                else:
                    raise ValueError((n, x))
            elif projected < 5:
                if x == 520:
                    tag = "ple" if prior == "_ple_ngram_ids_kernel" else "qsa.in"
                elif x == 208:
                    tag = attn + ".out"
                elif x == 18:
                    tag = "gdn.in" if "64x192_" in spec else "other"
                else:
                    tag = {
                        1248: "gdn.in",
                        832: "hc.up",
                        39: "hc.down",
                        136: "moe.in",
                        272: "moe.out",
                        20: "moe.in",
                    }[x]
            else:
                if "512x64_" in spec:
                    tag = "ple" if prior == "_ple_ngram_ids_kernel" else "qsa.in"
                elif "448x64_" in spec:
                    tag = attn + ".out" if "splitK" in spec else "hc.up"
                elif "64x32_" in spec:
                    tag = "gdn.in" if x == 4 else "moe.in"
                elif "64x64_" in spec:
                    tag = "hc.down" if x == 20 else "moe.in"
                elif "320x64_" in spec:
                    tag = "gdn.in"
                elif "80x64_" in spec:
                    tag = "hc.down"
                elif "112x64_" in spec:
                    tag = "moe.out"
                else:
                    tag = "other"
            if tag in ("gdn.in", "qsa.in"):
                attn = tag[:3]
        elif n == "splitKreduce_kernel":
            if x == 64:
                tag = attn + ".out"
            elif x == 2 and (not first or y == 4):
                tag = "gdn.in"
            elif x == 9 or (not first and x == 8):
                tag = "hc.down"
            else:
                tag = "other"
        elif "hc_down_silu" in n or n == "_hc_silu_kernel":
            tag = "hc.down"
        elif n.startswith(("_hc_", "_grouped_gemma_")):
            tag = "hc.other"
        elif n.startswith(
            (
                "Marlin",
                "act_and_mul",
                "topkGating",
                "count_and_sort_expert",
                "moe_align",
                "moe_sum",
                "dot_kernel",
                "reduce_1Block_kernel",
            )
        ):
            tag = "moe.core"
        elif n.startswith(("_qsa", "FilteredTopK", "persistent_topk")):
            tag = "qsa.core"
        elif (
            n.startswith(
                (
                    "gdn_prefill",
                    "layer_norm_fwd",
                    "_scatter_states",
                    "_gather_initial_states",
                    "fused_recurrent",
                    "_causal_conv1d",
                )
            )
            or "gdn_chunk_cutedsl" in n
            or (n == "elementwise_kernel" and x == 26112)
        ):
            tag = "gdn.core"
        elif n.startswith("_ple_") or (
            n == "vectorized_gather_kernel" and x in (16, 1024, 52224)
        ):
            tag = "ple"
        else:
            tag = "other"
        if n == "_ple_ngram_ids_kernel" or n.startswith("nvjet_"):
            prior = n
        yield tag
    assert projected == (6 if first else 1)
    assert graphs == ({} if first else {254: 1178}), graphs


def busy_time(rows):
    """Union in nanoseconds across all streams in start order."""
    duration = end = prior = 0
    for a, b, *_ in rows:
        assert prior <= a < b
        prior = a
        duration += max(0, b - max(a, end))
        end = max(end, b)
    return duration


def projection_budget(rows):
    """Account for all observed work left outside six large projection kernels.

    This is interval accounting on an existing trace. The schedule could
    change after modifying a kernel, so the remainder is not a prediction.
    """
    stop = next(i for i, row in enumerate(rows) if row[2] == "ProjectStored")
    first = rows[: stop + 1]
    assert max(r[1] for r in first) == first[-1][1]
    names = {"Measure", "Screen", "Repair", "ProjectTile", "Up", "Norms"}
    active = busy_time(first)
    projection = busy_time(r for r in first if r[2] in names)
    rest = busy_time(r for r in first if r[2] not in names)
    elapsed = first[-1][1] - first[0][0]
    counts = Counter()
    sums = Counter()
    gaps = Counter()
    previous = None
    edge = first[0][0]
    for a, b, name, *_ in first:
        counts[name] += 1
        sums[name] += b - a
        if a > edge:
            gaps[f"{previous} to {name}"] += a - edge
        if b > edge:
            previous, edge = name, b
    assert sum(gaps.values()) == elapsed - active
    return {
        "elapsed_ns": elapsed,
        "active_ns": active,
        "idle_ns": elapsed - active,
        "projection_names": sorted(names),
        "projection_ns": projection,
        "remaining_ns": rest,
        "intersection_ns": projection + rest - active,
        "kernels": {key: [counts[key], sums[key]] for key in sorted(counts)},
        "gaps_ns": dict(gaps),
    }


def copy_intervals(blocks):
    """Bound time between adjacent CPU calls by the corresponding GPU gap."""
    busy = between = gaps = raw = aligned = 0
    previous = None
    for start, end, enter, leave, size in blocks:
        assert enter <= start < end <= leave and size > 0
        if previous is not None:
            stop, returned = previous
            assert returned <= enter
            gaps += start - stop
            between += enter - returned
        busy += end - start
        raw += size
        aligned += (size + 4095) // 4096 * 4096
        previous = end, leave
    assert blocks and busy + gaps == blocks[-1][1] - blocks[0][0]
    return dict(
        blocks=len(blocks),
        raw_bytes=raw,
        aligned_bytes=aligned,
        copy_ns=busy,
        gaps_ns=gaps,
        between_calls_ns=between,
    )


def transfer_budget(path, rows):
    """Select the one full prefix transfer and the four FP8 loads in this trace."""
    stop = next(i for i, row in enumerate(rows) if row[2] == "ProjectStored")
    first = rows[: stop + 1]
    copies = {}
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as con:
        query = """
            select m.start, m.end, m.streamId, m.copyKind, m.bytes,
                   r.start, r.end, r.globalTid, s.value
            from CUPTI_ACTIVITY_KIND_MEMCPY m
            join CUPTI_ACTIVITY_KIND_RUNTIME r on m.correlationId = r.correlationId
            join StringIds s on s.id = r.nameId
            where m.start < ? and (r.globalTid >> 24) = (m.globalPid >> 24)
        """
        for a, b, stream, kind, size, enter, leave, tid, name in con.execute(
            query, (first[-1][1],)
        ):
            key = (a, b, stream)
            assert key not in copies
            copies[key] = (kind, size, enter, leave, tid, name)

    blocks, loads, positions, threads = [], [], [], set()
    edge = first[0][0]
    for i, (a, b, label, *_, stream) in enumerate(first):
        if label == "MEMCPY":
            kind, size, enter, leave, tid, name = copies.pop((a, b, stream))
            if kind == 2 and name == "cudaMemcpy_v3020":
                assert a >= edge
                positions.append(i)
                blocks.append((a, b, enter, leave, size))
                threads.add((tid, stream))
            if kind == 1 and first[i + 1][2] == "Fp8ToBf16Kernel" and size >= 4095 * 2048:
                assert first[i - 1][2] == "Combine35" and first[i - 1][1] == edge
                assert name == "cudaMemcpyAsync_v3020" and edge <= enter <= a
                loads.append(dict(bytes=size, gap_ns=a - edge, before_submit_ns=enter - edge))
                threads.add((tid, stream))
        edge = max(edge, b)
    assert not copies and len(threads) == 1
    assert len(positions) == 124 and positions[-1] - positions[0] == 123
    assert [entry["bytes"] for entry in loads] == [4096 * 2048] * 3 + [4095 * 2048]
    return {"prefix": copy_intervals(blocks), "fp8": loads}


def reconstruct(q4t, reference, *, budget=None, transfers=None):
    assert digest(q4t) == Q4T_SHA and digest(reference) == REFERENCE_SHA, (
        "unexpected trace export"
    )
    engine_rows = open_trace(q4t, 735727)
    q = split(engine_rows, lambda n, x, y, z: n == "ProjectStored", q4_group)
    if budget is not None:
        budget.update(projection_budget(engine_rows))
        assert q["windows"][0][:3] == [
            budget[k] for k in ("elapsed_ns", "active_ns", "idle_ns")
        ]
    if transfers is not None:
        transfers.update(transfer_budget(q4t, engine_rows))
    # vLLM scores each chunk. Keep five interim projections in the first
    # interval without counting them as output token boundaries.
    rows = open_trace(reference, 963215)
    assert [
        x
        for a, b, n, x, y, z, g, s in rows
        if n == "vectorized_gather_kernel" and not g and x in (3264, 64)
    ] == [3264] * 5 + [64]
    v = split(rows, lambda n, x, y, z: n == VOCAB and x == 1940, ref_group, discarded=5)
    return {"q4t": q, "vllm": v}


def summarize(run, phase):
    """Return per-window milliseconds, separating activity sums and unions."""
    windows = run["windows"]
    assert len(windows) == 256, "incomplete output"
    lo, hi = PARTS[phase]
    part = windows[lo:hi]
    for elapsed, busy, idle, large, moe in part:
        assert all(type(n) is int for n in (elapsed, busy, idle, large, moe))
        assert busy + idle == elapsed and 0 <= large <= idle and 0 <= moe <= busy, (
            "invalid union"
        )
    costs = run["stages"][phase]
    assert costs["vocab"][0] == hi - lo
    assert all(type(n) is int and n > 0 for pair in costs.values() for n in pair)
    span, active, gaps, _, experts = map(sum, zip(*part))
    ms = (hi - lo) * 1e6
    total = sum(ns for _, ns in costs.values())
    assert (
        total >= active
        and sum(ns for name, (_, ns) in costs.items() if name.startswith("moe.")) >= experts
    )
    return {
        "elapsed": span / ms,
        "active": active / ms,
        "idle": gaps / ms,
        "overlap": (total - active) / ms,
        "moe.union": experts / ms,
        **{name: ns / ms for name, (_, ns) in costs.items()},
    }


def packed_group(rows, stage):
    """Resolve C8's packed outputs against the 40 ordered layer positions."""
    normal = [
        (a, b, "ProjectWide" if n == "Output" else n, x, y, z, g, s)
        for a, b, n, x, y, z, g, s in rows
    ]
    assert sum(r[2] == "RestoreOutput" for r in rows) == (160 if stage == "first" else 0)
    assert sum(r[2] == "Output" for r in rows) == 40
    for row, tag in zip(rows, q4_group(normal, stage), strict=True):
        if row[2] == "RestoreOutput":
            assert row[3:6] == (4096, 1, 1)
            tag = "restore.output"
        elif row[2] == "Output":
            assert tag in ("gdn.out", "qsa.out")
        else:
            assert tag not in ("gdn.out", "qsa.out") or row[2] == "ProjectTile"
        yield tag


def expert_offsets(items):
    """Return start order, signed offset and durations in nanoseconds."""
    names = [r[2] for r in items]
    assert len(items) == 10 and names[0] == "ProjectMoe" and names[-1] == "MoECombineKernel"
    assert all(items[0][0] <= a < b <= items[-1][1] for a, b, *_ in items)
    assert all(x[0] <= y[0] for x, y in zip(items, items[1:]))
    shared = ("SwiGLUKernel", "ProjectRow")
    routed = [r for r in items if r[2] not in shared]
    main = [r[2] for r in routed]
    assert len(main) == 8 and names.count("ProjectRow") == names.count("SwiGLUKernel") == 1
    assert len({r[-1] for r in routed}) == 1
    assert main[3].startswith("nvjet_sm110_ootst_256x128_")
    assert main[5].startswith("nvjet_sm110_ootst_128x128_")
    assert main[1:3] == ["RouterTopkKernel", "PrepareMoEDecodeKernel"]
    assert main[4] == "PrepareMoEDecodeKernel" and main[6] == "CombineMoEDecodeKernel"
    act = items[names.index("SwiGLUKernel")]
    out = items[names.index("ProjectRow")]
    assert act[-1] == out[-1] and items[0][1] <= act[0] < act[1] <= out[0]
    assert out[1] <= items[-1][0]
    # Both exports record overlapping timestamps on the routed stream
    # for preparation and its matrix multiply. Keep the observed start
    # times and use the outer span, without adding individual durations.
    sequence = items if act[-1] == routed[0][-1] else routed
    for left, right in zip(sequence, sequence[1:]):
        if left[1] > right[0]:
            assert left[2] == "PrepareMoEDecodeKernel" and right[2] in (main[3], main[5])
            assert left[1] < right[1]
    u, v = routed[3][:2]
    g, h = routed[5][:2]
    s, t = out[:2]
    if s < u:
        key = "before_up"
    elif s < v:
        key = "up_active"
    elif s < g:
        key = "between"
    else:
        key = "down" if s < h else "after"
    return key, (s - u, t - s, v - u, h - g, items[-1][1] - items[0][0])


def expert_order(rows):
    """Summarize the 40 per-layer expert groups for each of the last 225 tokens."""
    rows = [r for r in rows if r[2] not in ("MEMSET", "MEMCPY")]
    groups = defaultdict(list)
    ends = [b for a, b, n, *_ in rows if n == "ProjectStored"]
    assert len(ends) == 256
    start, end = PARTS["steady"]
    count = 0
    step = start
    for i, row in enumerate(rows):
        if step == end:
            break
        if row[0] < ends[start - 1]:
            continue
        if row[2] == "ProjectStored":
            assert count == 40
            count = 0
            step += 1
        elif row[2] == "ProjectMoe":
            items = rows[i : i + 10]
            key, values = expert_offsets(items)
            assert items[-1][1] <= ends[step]
            groups[key].append(values)
            count += 1
    assert step == end
    return {
        k: {
            "count": len(v),
            "mean_ns": [statistics.mean(col) for col in zip(*v)],
            "median_ns": [statistics.median(col) for col in zip(*v)],
        }
        for k, v in groups.items()
    }


def active_sets(start, end, rows, labels):
    """Count each nanosecond once, even for nested launches in one group."""
    events = []
    for (a, b, *_), tag in zip(rows, labels, strict=True):
        assert start <= a < b <= end
        group = tag.split(".")[0] if tag.startswith(("moe.", "hc.")) else tag
        if group in ("restore.output", "chunk.vocab"):
            group = "other"
        assert group and group != "gap" and "+" not in group
        events.extend(((a, 1, group), (b, -1, group)))
    current = Counter()
    bins = Counter()
    previous = start
    for time, change, group in sorted(events):
        if time > previous:
            bins["+".join(sorted(current)) or "gap"] += time - previous
        current[group] += change
        assert current[group] >= 0
        if not current[group]:
            del current[group]
        previous = time
    if previous < end:
        bins["gap"] += end - previous
    assert not current and sum(bins.values()) == end - start
    return bins


def check_bins(bins, windows):
    """Cross-check the partition against the original five-column windows."""
    assert all(type(value) is int and value > 0 for value in bins.values())
    union = Counter()
    alone = {}
    for key, value in bins.items():
        if key == "gap":
            continue
        labels = key.split("+")
        assert labels == sorted(set(labels)) and "gap" not in labels and "" not in labels
        for label in labels:
            union[label] += value
        if len(labels) == 1:
            alone[key] = value
    elapsed, busy, gap, _, experts = map(sum, zip(*windows, strict=True))
    assert sum(bins.values()) == elapsed == busy + gap
    assert bins.get("gap", 0) == gap and union["moe"] == experts
    return dict(n=len(windows), ns=bins, union_ns=union, alone_ns=alone)


def compare_intervals(directory, exports):
    """Replay the two public time segments for each of three measured workers."""
    path = directory / "exclusive-terms.json"
    assert digest(path) == EXCLUSIVE_SHA, "unexpected interval counts"
    counts = json.loads(path.read_bytes())
    base = directory.parent / "qwen4-35b-ordinary-flow-20270102" / "timeline.json"
    packed = directory.parent / "qwen4-35b-output-pack-20270102" / "timeline.json"
    assert digest(base) == TIMELINE_SHA and digest(packed) == PACKED_TIMELINE_SHA
    original = json.loads(base.read_bytes())
    sources = {
        "f7f859a88": (Q4T_SHA, 735727, original["q4t"], q4_group),
        "vllm": (REFERENCE_SHA, 963215, original["vllm"], ref_group),
        "bce75f7a2": (PACKED_SHA, 1015339, json.loads(packed.read_bytes()), packed_group),
    }
    assert set(counts) == set(sources)
    provided = {}
    if exports:
        provided = {digest(p): p for p in exports}
        assert len(provided) == 2 and Q4T_SHA in provided
        assert provided.keys() <= {Q4T_SHA, REFERENCE_SHA, PACKED_SHA}
    for key, (sha, pid, recorded, label) in sources.items():
        result = counts[key]
        assert (result["trace"], result["pid"]) == (sha, pid)
        bins = defaultdict(Counter)
        if sha in provided:
            rows = open_trace(provided[sha], pid)

            def anchor(name, width, _y, _z):
                if key == "vllm":
                    return name == VOCAB and width == 1940
                return name == "ProjectStored"

            assert split(
                rows, anchor, label, discarded=5 if key == "vllm" else 0, intervals=bins
            ) == recorded
        for name, phase in (("prefill", "first"), ("steady", "steady")):
            lo, hi = PARTS[phase]
            windows = recorded["windows"][lo:hi]
            assert len(windows) == hi - lo
            record = result[name]
            cells = bins[phase] if sha in provided else record["ns"]
            assert check_bins(cells, windows) == record
            divisor = len(windows) * 1e6
            ms = {group: count / divisor for group, count in cells.items()}
            print(key, name, "ms per window", json.dumps(ms, sort_keys=True))


def compare_experts(directory, paths):
    raw = (directory / "timeline.json").read_bytes()
    detail = (directory / "expert-order.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PACKED_TIMELINE_SHA, "unexpected C8 timeline"
    assert hashlib.sha256(detail).hexdigest() == ORDER_SHA, "unexpected expert order"
    run = json.loads(raw)
    order = json.loads(detail)
    if paths:
        baseline, packed = paths
        assert digest(baseline) == Q4T_SHA and digest(packed) == PACKED_SHA
        old = open_trace(baseline, 735727)
        new = open_trace(packed, 1015339)
        assert split(new, lambda n, x, y, z: n == "ProjectStored", packed_group) == run
        assert {"f7f859a88": expert_order(old), "bce75f7a2": expert_order(new)} == order
    for version in ("f7f859a88", "bce75f7a2"):
        assert sum(group["count"] for group in order[version].values()) == 225 * 40
        for name, group in sorted(order[version].items()):
            span = group["mean_ns"][-1] / 1e3
            print(version, name, group["count"], "groups, mean span us", span)
    print("steady ms", summarize(run, "steady")["elapsed"])


def main():
    if not __debug__:
        raise RuntimeError("run without Python -O to enable the trace checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--exports",
        type=Path,
        nargs=2,
        metavar=("BASELINE", "SECOND"),
        help="16K q4t and vLLM traces, or q4t and C8 with --expert-order or --exclusive",
    )
    report = parser.add_mutually_exclusive_group()
    report.add_argument(
        "--budget",
        action="store_true",
        help="print q4t first-window accounting as JSON",
    )
    report.add_argument(
        "--transfers", action="store_true", help="print q4t first-window transfer gaps as JSON"
    )
    report.add_argument(
        "--expert-order",
        action="store_true",
        help="check packed output grids and compare shared and routed expert start times",
    )
    report.add_argument(
        "--exclusive",
        action="store_true",
        help="separate time with one active group from cross-stream overlap",
    )
    args = parser.parse_args()
    if args.exclusive:
        compare_intervals(args.directory, args.exports)
        return
    if args.expert_order:
        compare_experts(args.directory, args.exports)
        return
    if (args.budget or args.transfers) and not args.exports:
        parser.error("transfer and activity reports require --exports")
    path = args.directory / "timeline.json"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TIMELINE_SHA, "unexpected 16K timeline"
    data = json.loads(raw)
    assert set(data) == {"q4t", "vllm"}
    if args.exports:
        budget = {} if args.budget else None
        transfers = {} if args.transfers else None
        assert reconstruct(*args.exports, budget=budget, transfers=transfers) == data, (
            "trace differs from published timeline"
        )
        if budget is not None or transfers is not None:
            print(json.dumps(budget or transfers, sort_keys=True, indent=2))
            return
    for phase in PARTS:
        q, v = (summarize(data[key], phase) for key in ("q4t", "vllm"))
        print(f"{phase:<18}    q4t ms    vLLM ms   delta ms")
        for key in sorted(q.keys() | v.keys()):
            a, b = q.get(key, 0), v.get(key, 0)
            print(f"{key:<18} {a:9.3f} {b:10.3f} {a - b:+10.3f}")


if __name__ == "__main__":
    main()
