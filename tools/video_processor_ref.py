#!/usr/bin/env python3
"""Generate video preprocessing fixtures on CPU from local processor metadata.

The six cases disable frame sampling, exercise odd-frame padding and include
one bicubic resize. Save lossless PNG frames together with the reference grid
and flattened processor values used by the engine tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def metadata(path):
    config = json.loads(path.read_bytes())
    if (config.get("video_processor_type") != "Qwen3VLVideoProcessor" or
            [config.get(k) for k in ("patch_size", "temporal_patch_size", "merge_size")] != [16, 2, 2] or
            config.get("image_mean") != [0.5] * 3 or config.get("image_std") != [0.5] * 3 or
            config.get("size") != {"longest_edge": 25165824, "shortest_edge": 4096}):
        raise ValueError("expected the Qwen3.8-Flash-Next video processor settings")
    return {key: config[key] for key in ("size", "patch_size", "temporal_patch_size",
                                         "merge_size", "image_mean", "image_std")}


def make_frames(seed: int, n: int, h: int, w: int):
    """Deterministic synthetic RGB frames [n, h, w, 3] uint8."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)


def process(proc, frames):
    """Run the real video processor on `frames` (PIL list), return arrays.

    do_sample_frames=False: skip fps-based sampling so ALL provided frames are
    used (num_frames = len(frames), taken from the tensor shape). This makes the
    frame count deterministic and matches what the C++ processor will do (it
    receives an explicit frame list).
    """
    from PIL import Image
    pil_frames = [Image.fromarray(f) for f in frames]
    out = proc(videos=[pil_frames], return_tensors="np",
               do_sample_frames=False)
    pv = out["pixel_values_videos"]  # [L, C*T*P*P]
    grid = out["video_grid_thw"]  # [1, 3] = [t, h, w]
    return np.asarray(pv, dtype=np.float32), np.asarray(grid, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    settings = metadata(args.config)
    output = args.output.resolve()
    if any(output.is_relative_to(parent) for parent in
           (args.config.parent.resolve(), args.config.resolve().parent)):
        ap.error("choose an output directory outside the processor metadata directory")
    args.output.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    from transformers import Qwen3VLVideoProcessor

    vp = Qwen3VLVideoProcessor(**settings)
    print(f"video processor: {type(vp).__name__}")
    print(f"  size={vp.size} min_frames={vp.min_frames} max_frames={vp.max_frames}")
    print(f"  patch={vp.patch_size} temporal={vp.temporal_patch_size} "
          f"merge={vp.merge_size}")

    cases = {
        # (seed, num_frames, h, w) — all frames used (do_sample_frames=False).
        # 224x320 / 448x640 are 32-multiples -> identity resize (bit-exact).
        # 225x321 is NOT -> real BICUBIC (validates the torchvision-vs-Pillow
        # backend tolerance).
        "v2_224x320": dict(seed=1, total=2, h=224, w=320),
        "v4_224x320": dict(seed=2, total=4, h=224, w=320),
        "v8_224x320": dict(seed=3, total=8, h=224, w=320),
        "v5_odd_224x320": dict(seed=4, total=5, h=224, w=320),
        "v4_448x640": dict(seed=5, total=4, h=448, w=640),
        "v4_225x321_bicubic": dict(seed=6, total=4, h=225, w=321),
    }

    result = {}
    for name, c in cases.items():
        frames = make_frames(c["seed"], c["total"], c["h"], c["w"])
        # Save each frame as a lossless PNG so the C++ test decodes the
        # EXACT same uint8 pixels (stb_image decode of a lossless PNG is
        # bit-exact). This isolates the processor (resize+normalize+patchify)
        # from any RNG differences between numpy and C++.
        for fi in range(c["total"]):
            Image.fromarray(frames[fi]).save(
                args.output / f"video_frames_{name}_{fi}.png")
        pv, grid = process(vp, frames)
        t, gh, gw = [int(x) for x in grid[0]]
        L = t * gh * gw
        if pv.shape != (L, 1536) or not np.isfinite(pv).all():
            raise ValueError(f"invalid patches for {name}")
        # grid_t must equal ceil(total/2) (odd frames pad with the last frame)
        expect_t = (c["total"] + 1) // 2
        if t != expect_t:
            raise ValueError(f"unexpected temporal padding for {name}")
        print(f"  {name}: F={c['total']} grid=[{t},{gh},{gw}] L={L} "
              f"pv={pv.shape} min={pv.min():.4f} max={pv.max():.4f}")
        result[name] = {
            "seed": c["seed"],
            "num_frames": c["total"],
            "frame_h": c["h"],
            "frame_w": c["w"],
            "grid_thw": [t, gh, gw],
            "patch_dim": int(pv.shape[1]),
            "pixel_values": pv.tolist(),
        }

    out = args.output / "video_processor_ref.json"
    with out.open("x") as f:
        json.dump(result, f)
    print(f"wrote {out} ({len(result)} cases)")


if __name__ == "__main__":
    main()
