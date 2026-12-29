"""Small, CPU-only Qwen4-35B-A3B W4A4 reference for engine issue 1713.

Independent tensor arithmetic, no transformers imports or model-supplied code.
Only short text is admitted. At these lengths every causal key is selected.
"""

import argparse
import base64
import json
import math
from contextlib import ExitStack
from pathlib import Path

import tiktoken
import torch
from safetensors import safe_open
from torch.nn import functional as F

BASE = "model.language_model."
EOS = 248044
FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
E4M3 = torch.float8_e4m3fn


def tokenizer(root):
    document = json.loads((root / "tokenizer-compat/tokenizer.json").read_bytes())
    split = document["pre_tokenizer"]["pretokenizers"][0]
    ranks = {}
    for line in (root / "tiktoken.model").read_bytes().splitlines():
        token, rank = line.split()
        ranks[base64.b64decode(token, validate=True)] = int(rank)
    if set(ranks.values()) != set(range(EOS)) or len(ranks) != EOS:
        raise ValueError("not the pinned Qwen4 vocabulary")
    special = {x["content"]: x["id"] for x in document["added_tokens"]}
    return tiktoken.Encoding(name="q4t-check", pat_str=split["pattern"]["Regex"],
                             mergeable_ranks=ranks, special_tokens=special)


def bf(t):
    return t.bfloat16().float()


def quantize(x, scale):
    """Round activation groups to E4M3 scales and nearest-even E2M1."""
    if (not math.isfinite(scale) or scale <= 0 or x.shape[-1] % 16
            or not x.isfinite().all()):
        raise ValueError("invalid activation scale or shape")
    groups = x.unflatten(-1, (-1, 16))
    factors = (groups.abs().amax(-1, keepdim=True) / 6 / scale)
    factors = factors.clamp_max(448).to(E4M3).float()
    divisor = factors * scale
    scaled = groups.abs() * torch.where(divisor > 0, divisor.reciprocal(), 0.)
    edges = (FP4[1:] + FP4[:-1]) / 2
    index = torch.bucketize(scaled.contiguous(), edges)
    index += ((index % 2 == 1) & (scaled == edges[index.clamp_max(6)])).long()
    return (groups.sign() * FP4[index] * factors).flatten(-2)


def unpack(packed, block):
    """Even input columns occupy the low nibble."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    dense = FP4[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    return (dense.unflatten(-1, (-1, 16)) * block.float().unsqueeze(-1)).flatten(-2)


def norm(x, w):
    return bf(x * (x.square().mean(-1, keepdims=True) + 1e-6).rsqrt() * (1 + w))


def conv(x, w, dilation=1):
    result = torch.zeros_like(x)
    for i in range(4):
        shift = dilation * (3 - i)
        if shift < len(x):
            result[shift:] += x[:len(x)-shift] * w[:, 0, i]
    return bf(F.silu(result))


def row_ids(tokens, multipliers, sizes, offsets):
    history = [EOS, EOS]
    for token in tokens:
        current = token * multipliers[0]
        rows = []
        for shift in (1, 2):
            current ^= history[-shift] * multipliers[shift]
            for j in range((shift-1)*8, shift*8):
                rows.append(current % sizes[j] + offsets[j])
        yield rows
        history = [EOS if token == EOS else history[-1], token]


class Model:
    def __init__(self, root, stack):
        config = json.loads((root / "config.json").read_bytes())
        text = config["text_config"]
        if (config["model_type"] != "qwen4_moe" or
                (text["hidden_size"], text["num_hidden_layers"], text["num_experts"],
                 text["num_experts_per_tok"]) != (2048, 40, 256, 8)):
            raise ValueError("expected Qwen4-35B-A3B")
        index = json.loads((root / "model.safetensors.index.json").read_bytes())
        self.names = index["weight_map"]
        self.files = {}
        for filename in set(self.names.values()):
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("invalid shard name")
            self.files[filename] = stack.enter_context(
                safe_open(root / filename, framework="pt", device="cpu"))

    def read(self, key):
        return self.files[self.names[key]].get_tensor(key)

    def w(self, key):
        return self.read(key + ".weight").float()

    def linear(self, x, key):
        return bf(F.linear(x, self.w(key)))

    def project(self, x, key):
        block = self.read(key + ".weight_scale")
        scale = self.read(key + ".input_scale").item()
        alpha = self.read(key + ".weight_scale_2").item() * scale
        w = unpack(self.read(key + ".weight"), block)
        return bf(F.linear(quantize(x, scale), w) * alpha)

    def expert(self, x, prefix, shared=False):
        op = self.linear if shared else self.project
        middle = F.silu(op(x, prefix + "gate_proj")) * op(x, prefix + "up_proj")
        return op(bf(middle) if shared else middle, prefix + "down_proj")

    def moe(self, x, prefix):
        scores = self.linear(x, prefix + "gate")
        # Stable order resolves equal BF16 logits by ascending expert ID.
        experts = scores.argsort(descending=True, stable=True)[:, :8]
        weights = scores.gather(1, experts).softmax(-1)
        result = torch.zeros_like(x)
        for e in experts.unique().tolist():
            rows, slots = torch.where(experts == e)
            out = self.expert(x[rows], f"{prefix}experts.{e}.")
            result[rows] += out * weights[rows, slots, None]
        shared = self.expert(x, prefix + "shared_expert.", shared=True)
        gate = F.linear(x, self.w(prefix + "shared_expert_gate")).sigmoid()
        return bf(result + shared * gate)

    def mix(self, trunk, prefix):
        x = norm(trunk, self.w(prefix + "hc_norm").reshape(4, 2048)).flatten(1)
        down = bf(F.silu(self.linear(x, prefix + "input_mix_weight_down") / 4))
        gate = self.linear(down, prefix + "input_mix_weight_up").sigmoid()
        mixed = bf((x * gate).view(-1, 4, 2048).mean(1))
        if prefix == BASE + "hyper_connection_mixer.":
            return mixed
        inject = self.linear(x, prefix + "block_inject_weight")
        return mixed, bf(2 * (inject / 4).sigmoid()).unsqueeze(-1)

    def ple(self, trunk, tokens, prefix):
        p = prefix + "ple_embedding."
        params = [self.read(p + field).tolist() for field in
                  ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
        table = p + "ngram_embedding."
        vectors = []
        for ids in row_ids(tokens, *params):
            rows = []
            for i in ids:
                part, row = divmod(i, 1250028)
                rows.append(self.read(f"{table}shard_{part}.weight")[row].float())
            vectors.append(torch.cat(rows))
        x = bf(torch.stack(vectors) * self.read(table + "weight_scale").item())
        key = norm(self.linear(x, prefix + "key_proj").view(-1, 4, 2048),
                   self.w(prefix + "norm_key").view(4, 2048))
        query = norm(trunk, self.w(prefix + "norm_query").view(4, 2048))
        dot = (key * query).sum(-1, keepdim=True) / math.sqrt(2048)
        gate = bf((dot.sign() * (dot.abs() + 1e-6).sqrt()).sigmoid())
        value = bf(gate * self.linear(x, prefix + "value_proj")[:, None, :])
        h = norm(value, self.w(prefix + "norm_conv").view(4, 2048))
        local = conv(h.flatten(1), self.w(prefix + "conv1d"), 3).view_as(trunk)
        return bf(trunk + bf(value + local))

    def gdn(self, x, prefix):
        def linear(name):
            return self.linear(x, prefix + "in_proj_" + name)

        packed = conv(linear("qkv"), self.w(prefix + "conv1d"))
        q, k, v = packed.split([2048, 2048, 4096], -1)
        def unit(t):
            t = t.view(-1, 16, 128)
            return (t * (t.square().sum(-1, True) + 1e-6).rsqrt()).repeat_interleave(2, 1)
        # The single-sequence register scan stores both normalized vectors
        # in the BF16 projection buffer before the FP32 recurrence.
        q, k, v = bf(unit(q) / math.sqrt(128)), bf(unit(k)), v.view(-1, 32, 128)
        decay = self.read(prefix + "A_log").float().exp()
        alpha = (-F.softplus(linear("a") + self.read(prefix + "dt_bias")) * decay).exp()
        beta = linear("b").sigmoid()
        state = torch.zeros(32, 128, 128)
        outputs = []
        for i in range(len(x)):
            state *= alpha[i, :, None, None]
            delta = v[i] - torch.einsum("hi,hij->hj", k[i], state)
            state += (beta[i, :, None] * k[i]).unsqueeze(2) * delta.unsqueeze(1)
            outputs.append(torch.einsum("hi,hij->hj", q[i], state))
        h = bf(torch.stack(outputs))
        h = h * (h.square().mean(-1, True) + 1e-6).rsqrt() * self.w(prefix + "norm")
        return self.linear(bf(h.flatten(1) * linear("z").sigmoid()), prefix + "out_proj")

    def attention(self, x, prefix):
        def rotary(t):
            angles = torch.arange(len(t))[:, None, None] * (1e7 ** (-torch.arange(32)/32))
            a, b, rest = t.split([32, 32, 192], -1)
            return bf(torch.cat((a * angles.cos() - b * angles.sin(),
                                 a * angles.sin() + b * angles.cos(), rest), -1))

        q, gate = self.linear(x, prefix + "q_proj").view(-1, 16, 512).chunk(2, -1)
        q = rotary(norm(q, self.w(prefix + "q_norm")))
        k = self.linear(x, prefix + "k_proj").view(-1, 2, 256)
        k = rotary(norm(k, self.w(prefix + "k_norm"))).repeat_interleave(8, 1)
        v = self.linear(x, prefix + "v_proj").view(-1, 2, 256).repeat_interleave(8, 1)
        scores = torch.einsum("thd,shd->hts", q, k) / 16
        scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
        weights = (scores - scores.amax(-1, keepdim=True)).exp()
        result = torch.einsum("hts,shd->thd", bf(weights), v)
        result /= weights.sum(-1).T.unsqueeze(-1)
        # Sparse attention rounds its normalized value before output gating.
        return self.linear(bf(bf(result) * gate.sigmoid()).flatten(1), prefix + "o_proj")

    def layer(self, index, trunk, tokens):
        prefix = f"{BASE}layers.{index}."
        if index == 1:
            trunk = self.ple(trunk, tokens, prefix + "ple.")
        x, inject = self.mix(trunk, prefix + "attn_hyper_connection.")
        if index % 4 == 3:
            attn = self.attention(x, prefix + "self_attn.")
        else:
            attn = self.gdn(x, prefix + "linear_attn.")
        trunk = bf(trunk + inject * attn[:, None, :])
        x, inject = self.mix(trunk, prefix + "mlp_hyper_connection.")
        return bf(trunk + inject * self.moe(x, prefix + "mlp.")[:, None, :])

    def logits(self, trunk):
        mixed = self.mix(trunk[-1:], BASE + "hyper_connection_mixer.")
        return self.linear(mixed, "lm_head")[0]


def relative(actual, expected):
    if actual.shape != expected.shape or not actual.isfinite().all():
        raise ValueError("invalid native state")
    diff = torch.linalg.vector_norm((actual - expected).double())
    scale = torch.linalg.vector_norm(expected.double())
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("invalid reference state")
    return float(diff / scale)


def native(path, shape):
    if path.stat().st_size != math.prod(shape)*2:
        raise ValueError(f"bad capture length {path.name}")
    return torch.frombuffer(bytearray(path.read_bytes()),
                            dtype=torch.bfloat16).float().reshape(shape)


def verify(model, ids, capture=None, *, decode=None):
    if not 1 <= len(ids) <= 16 or not all(0 <= i < EOS for i in ids):
        raise ValueError("expected 1 to 16 ordinary tokens")
    initial = model.read(BASE + "embed_tokens.weight")[ids].float()
    trunk = initial[:, None, :].repeat(1, 4, 1)
    previous = trunk
    layers = []
    if capture and (capture / "ids.txt").read_text().split() != list(map(str, ids)):
        raise ValueError("capture prompt differs")
    for i in range(40):
        trunk = model.layer(i, trunk, ids)
        item = dict(layer=i, rms=trunk.square().mean().sqrt().item())
        if capture:
            actual = native(capture / f"layer-{i}.bf16", trunk.shape)
            isolated = model.layer(i, previous, ids) if i else trunk
            item.update(local_l2=relative(actual, isolated), chain_l2=relative(actual, trunk))
            previous = actual
        layers.append(item)
    logits = model.logits(trunk)
    if not logits.isfinite().all():
        raise ValueError("nonfinite logits")
    top = logits.topk(5)
    result = dict(ids=ids, layers=layers, first=logits.argmax().item(),
                  top_ids=top.indices.tolist(), top_values=top.values.tolist())
    if decode:
        actual = native(decode / "decode.bf16", logits.shape)
        result.update(native_second=actual.argmax().item(),
                      decode_l2=relative(actual, logits))
    if capture:
        actual = native(capture / "logits.bf16", logits.shape)
        result.update(native_first=actual.argmax().item(),
                      logits_l2=relative(actual, logits),
                      head_l2=relative(actual, model.logits(previous)))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--next", action="store_true",
                        help="also compute the second greedy token by re-prefill")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tok = tokenizer(args.root)
    ids = tok.encode_ordinary(args.prompt)
    with ExitStack() as stack:
        model = Model(args.root, stack)
        result = verify(model, ids, args.capture)
        if args.next:
            step = verify(model, ids + [result["first"]], decode=args.capture)
            result["second"] = step["first"]
            if args.capture:
                for key in ("native_second", "decode_l2"):
                    result[key] = step[key]
        print(json.dumps(result, allow_nan=False), flush=True)
        if args.capture and (
                result["native_first"] != result["first"] or
                (args.next and (result["native_second"] != result["second"]
                                or result["decode_l2"] > 0.15)) or
                result["logits_l2"] > 0.15 or result["head_l2"] > 0.01 or
                max(row["local_l2"] for row in result["layers"]) > 0.05):
            raise SystemExit("reference comparison failed")


if __name__ == "__main__":
    main()
