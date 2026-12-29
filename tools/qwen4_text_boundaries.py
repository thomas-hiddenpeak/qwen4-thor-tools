"""Isolate Qwen4-35B text operators from accumulated NVFP4 rounding.

Offline only. Takes an existing text capture plus a direct generate trace with
Q4T_MLP_DUMP=diag and Q4T_MOE_DUMP=diag. Does not run an executable or modify
the checkpoint. Always run the separate unconditional reference as well.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_text_reference import BASE, Model, bf, native, relative, tokenizer

LAYERS = 40
PROMPT = "The capital of France is"
IDS = [760, 6511, 314, 9338, 369]
TOKENS = [11751, 13]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def tensor(path, dtype, shape):
    data = path.read_bytes()
    check(len(data) == dtype.itemsize * shape[0] * shape[1], "trace length")
    return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


def routes(x, w, ids, weights):
    """Check all top-eight sets, probabilities and order against FP64 dots.

    An adjacent BF16 code is allowed *only* at a measured rounding boundary.
    It cannot change the selected set. Require a unique explanation of
    both softmax and stable order with at most one such code per row.
    """
    high = x.double() @ w.double().T
    logits = bf(high)
    expected = logits.argsort(descending=True, stable=True)[:, :8]
    check(torch.equal(expected.sort().values, ids.sort().values), "router set")
    check(weights.isfinite().all() and (weights > 0).all(), "router probability")
    score = logits.gather(1, ids.long())
    differences = []
    for row in range(len(x)):
        def matches(candidate):
            revised = logits[row].scatter(0, ids[row].long(), candidate)
            order = revised.argsort(descending=True, stable=True)[:8]
            return (torch.equal(order, ids[row]) and
                    torch.allclose(candidate.softmax(0), weights[row],
                                   rtol=1e-5, atol=1e-7))

        if matches(score[row]):
            continue
        explanations = []
        for slot, expert in enumerate(ids[row].tolist()):
            value = high[row, expert].item()
            a = score[row, slot].bfloat16()
            direction = float('inf') if value > a.item() else -float('inf')
            b = torch.nextafter(a, torch.full_like(a, direction))
            midpoint = (a.item() + b.item()) / 2
            if abs(value - midpoint) > 1e-5 * max(1., abs(value)):
                continue
            candidate = score[row].clone()
            candidate[slot] = b
            if matches(candidate):
                explanations.append(dict(row=row, expert=expert, exact=value,
                                         midpoint=midpoint, cpu=a.item(), actual=b.item()))
        check(len(explanations) == 1, "unexplained router weight or order")
        differences.extend(explanations)
    return differences


def parts(actual, expected):
    return dict(prefill=relative(actual[:-1], expected[:-1]),
                decode=relative(actual[-1:], expected[-1:]))


def read_trace(folder, index, name, dim, dtype=torch.bfloat16):
    def read(step):
        n = len(IDS) if step < 2 else 1
        if name == 'mix':
            path = folder / f"diag_mix_{step*(2*LAYERS+1)+2*index}.bin"
        else:
            path = folder / f"diag_m{step*LAYERS+index}.{name}.bin"
        return tensor(path, dtype, (n, dim))

    prefill = read(1)
    check(torch.equal(prefill, read(0)), f"warmup differs at {index} {name}")
    return torch.cat((prefill, read(2)))


def check_replay(capture, vocabulary=248320):
    decoded = (capture / "decode.bf16").read_bytes()
    check(len(decoded) == vocabulary * 2 and
          (capture / "replay.bf16").read_bytes() == decoded, "independent decode")


def audit(model, capture, trace):
    check_replay(capture)
    check((capture / "ids.txt").read_text().split() == list(map(str, IDS)), "prompt IDs")
    sequence = IDS + TOKENS[:1]
    previous = model.read(BASE + "embed_tokens.weight")[sequence].float()
    previous = previous[:, None, :].repeat(1, 4, 1)
    results = []
    for i in range(LAYERS):
        prefix = f"{BASE}layers.{i}."

        def read(name, dim=2048):
            return read_trace(trace, i, name, dim).float()

        actual = read("out", 8192).reshape_as(previous)
        copy = native(capture / f"layer-{i}.bf16", actual[:-1].shape)
        check(torch.equal(actual[:-1], copy), f"independent slot {i}")
        if i == LAYERS - 1:
            check(torch.equal(copy, native(capture / "full.bf16", copy.shape)),
                  "full prefill changed")
        layer = dict(layer=i, trunk=parts(actual, model.layer(i, previous, sequence)))
        before = read("trunk_in", 8192).reshape_as(previous)
        if i == 1:
            layer["ple"] = parts(before, model.ple(previous, sequence, prefix + "ple."))
        else:
            check(torch.equal(before, previous), "broken residual history")
        x = read("mix")
        mixed, inject = model.mix(before, prefix + "attn_hyper_connection.")
        layer["mix"] = parts(x, mixed)
        # Replay the known keys independently, including the sixth token.
        # No native KV or GDN recurrent state is fed to this computation.
        expected = (model.attention(x, prefix + "self_attn.") if i % 4 == 3
                    else model.gdn(x, prefix + "linear_attn."))
        attention = read("attn_out")
        layer["attention"] = parts(attention, expected)
        residual = bf(before + inject * attention[:, None, :])
        hidden, inject = model.mix(residual, prefix + "mlp_hyper_connection.")
        x = read("moe_in")
        layer["mix_moe"] = parts(x, hidden)
        layer["rounding"] = routes(
            x, model.w(prefix + "mlp.gate"),
            read_trace(trace, i, "eid", 8, torch.int32),
            read_trace(trace, i, "rw", 8, torch.float32))
        out = read("moe_out")
        layer["moe"] = parts(out, model.moe(x, prefix + "mlp."))
        layer["combine"] = parts(actual, bf(residual + inject * out[:, None, :]))
        results.append(layer)
        previous = actual
    heads = []
    for end, label, token in ((-1, "logits", TOKENS[0]), (None, "decode", TOKENS[1])):
        expected = model.logits(previous[:end])
        actual = native(capture / (label + ".bf16"), expected.shape)
        check(expected.argmax().item() == actual.argmax().item() == token, label)
        heads.append(relative(actual, expected))
    return dict(layers=results, head_l2=heads, ids=IDS, greedy=TOKENS)


def limits(result):
    check(max(result['head_l2']) <= .01, "head")
    for i, row in enumerate(result["layers"]):
        for key in ("trunk", "attention", "moe", "mix", "mix_moe", "combine", "ple"):
            if key == "ple" and i != 1:
                continue
            value = row[key]
            check(max(value["prefill"], value["decode"]) <= (.05 if key == "trunk" else .01),
                  f"layer {i} {key} error")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "capture", "trace"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    check(tokenizer(args.root).encode_ordinary(PROMPT) == IDS, "tokenizer")
    with ExitStack() as stack:
        result = audit(Model(args.root, stack), args.capture, args.trace)
    print(json.dumps(result, allow_nan=False), flush=True)
    limits(result)


if __name__ == "__main__":
    main()
