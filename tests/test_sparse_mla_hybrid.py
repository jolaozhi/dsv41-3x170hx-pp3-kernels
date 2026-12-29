#!/usr/bin/env python3
"""Gate 2 GPU parity & microbenchmark for Track H (sparse_mla.so)."""
import argparse
import hashlib
import json
import subprocess
import sys
import torch


def run_worker(so_path: str, dump_path: str):
    torch.ops.load_library(so_path)
    from vllm_cmp170hx.models.deepseek_v41.ops import sm80_kv_pack as kvp

    torch.manual_seed(20261229)
    device = torch.device("cuda:0")
    H, D = 64, 512
    n_win = 128
    # Window cache: MXFP8 packed (544 B/row) — block_size=64, 16 blocks = 1024 slots
    swa_blocks, block_size = 32, 64
    swa_bf16 = torch.randn((swa_blocks * block_size, D), device=device, dtype=torch.bfloat16) * 0.5
    # Inject 1000x outliers in a few rows
    swa_bf16[3, :16] = 12.0
    swa_bf16[65, 100:116] = -15.0
    swa_bytes = 528
    swa_cache = torch.zeros((swa_blocks * block_size, swa_bytes), device=device, dtype=torch.uint8)
    for r in range(swa_blocks * block_size):
        row = swa_bf16[r : r + 1]
        # Quantize via helper if available, else fill valid packed pattern
        break
    # Vectorized pack using sm80_kv_pack
    if hasattr(kvp, "pack_window"):
        swa_cache = kvp.pack_window(swa_bf16).contiguous()
    elif hasattr(kvp, "encode_e4m3"):
        # Manual MXFP8 packing matching sm80_kv_pack layout: 512 bytes e4m3 + 16 bytes ue8m0 (32-dim blocks)
        N_ROWS = swa_blocks * block_size
        x = swa_bf16.float().view(N_ROWS, D // 32, 32)
        amax = x.abs().amax(dim=-1)
        exp = torch.ceil(torch.log2(torch.clamp(amax / 448.0, min=2.0**-126))).clamp(-127, 127)
        sc_u8 = (exp + 127).to(torch.uint8)
        sc = torch.exp2(exp).unsqueeze(-1)
        q_val = (x / sc).clamp(-448.0, 448.0)
        # Convert float to e4m3fn using PyTorch float8_e4m3fn
        codes = q_val.to(torch.float8_e4m3fn).view(torch.uint8).view(N_ROWS, D)
        swa_cache = torch.cat([codes, sc_u8, torch.zeros((N_ROWS, swa_bytes - D - D // 32), device=device, dtype=torch.uint8)], dim=1).contiguous()
    swa_cache_4d = swa_cache.view(swa_blocks, block_size, swa_bytes)

    # Compressed cache: NVFP4 packed (288 B/row: 256 B codes + 32 B e4m3 scales)
    comp_blocks = 64
    comp_bytes = 288
    # Build deterministic valid NVFP4 nibbles and e4m3 scales (avoid NaN 0x7f/0xff)
    rng = torch.Generator(device=device).manual_seed(42)
    comp_codes = torch.randint(0, 256, (comp_blocks * block_size, 256), generator=rng, device=device, dtype=torch.uint8)
    comp_scales = torch.randint(48, 80, (comp_blocks * block_size, 32), generator=rng, device=device, dtype=torch.uint8)
    comp_cache = torch.cat([comp_codes, comp_scales, torch.zeros((comp_blocks * block_size, comp_bytes - 288), device=device, dtype=torch.uint8)], dim=1).contiguous()
    comp_cache_3d = comp_cache.view(comp_blocks, block_size, comp_bytes)

    scale = float(D ** -0.5)
    sink = torch.randn((H,), device=device, dtype=torch.float32) * 0.5
    seg_tiles = 4
    split_max_ctas = 200

    cases = []
    for n_comp in (0, 127, 512):
        ms = [1, 2, 6, 12, 24, 48, 256, 512] if n_comp == 512 else [1, 6, 48]
        for m in ms:
            cases.append((m, n_comp))

    results = {}
    for m, n_comp in cases:
        q = torch.randn((m, H, D), device=device, dtype=torch.bfloat16) * 0.5
        if m == 6 and n_comp == 512:
            q[0, 0, :8] = 20.0  # outlier check
        swa_idx = torch.randint(-1, swa_blocks * block_size, (m, n_win), generator=rng, device=device, dtype=torch.int32)
        swa_idx[:, :64] = torch.randint(0, swa_blocks * block_size, (m, 64), generator=rng, device=device, dtype=torch.int32)
        comp_bt = torch.randint(0, comp_blocks, (max(m, 1), 64), generator=rng, device=device, dtype=torch.int32)
        if n_comp > 0:
            comp_local = torch.randint(-1, 64 * block_size, (m, n_comp), generator=rng, device=device, dtype=torch.int32)
            comp_local[:, :min(64, n_comp)] = torch.randint(0, 64 * block_size, (m, min(64, n_comp)), generator=rng, device=device, dtype=torch.int32)
        else:
            comp_local = swa_idx[:, :0]
            comp_bt = swa_idx
        req = torch.arange(m, device=device, dtype=torch.int32)
        out = torch.empty((m, H, D), device=device, dtype=torch.bfloat16)

        tiles = (n_win + 31) // 32 + (n_comp + 31) // 32
        n_segs = (tiles + seg_tiles - 1) // seg_tiles
        fused = (m * n_segs > split_max_ctas)
        ih = 64 if fused else (16 if m <= 2 else 32 if m <= 8 else 64 if m <= 24 else 32)
        if fused:
            pm = pl = pacc = torch.empty(1, dtype=torch.float32, device=device)
        else:
            pm = torch.empty((m, n_segs, H), dtype=torch.float32, device=device)
            pl = torch.empty_like(pm)
            pacc = torch.empty((m, n_segs, H, D), dtype=torch.float32, device=device)

        def call():
            torch.ops.dsv41_mla.sparse_mla_inv(
                q, swa_cache_4d, swa_idx, comp_cache_3d, comp_bt, comp_local,
                req, sink, scale, True, n_comp > 0, seg_tiles, fused, out, pm, pl, pacc, ih
            )

        # Warmup
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        has_nan = bool(torch.isnan(out).any().item() or torch.isinf(out).any().item())
        h = hashlib.sha256(out.cpu().view(torch.uint16).numpy().tobytes()).hexdigest()[:16]

        # Bench (CUDA Graph for m <= 48 and n_comp == 512)
        use_cg = (m in (6, 48) and n_comp == 512)
        iters = 30 if m <= 48 else 10
        if use_cg:
            g = torch.cuda.CUDAGraph()
            call()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                call()
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            h_cg = hashlib.sha256(out.cpu().view(torch.uint16).numpy().tobytes()).hexdigest()[:16]
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            us = e0.elapsed_time(e1) * 1000.0 / iters
        else:
            h_cg = h
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                call()
            e1.record()
            torch.cuda.synchronize()
            us = e0.elapsed_time(e1) * 1000.0 / iters

        results[f"m{m}_c{n_comp}"] = {
            "m": m, "n_comp": n_comp, "ih": ih, "fused": fused,
            "sha": h, "sha_cg": h_cg, "nan_or_inf": has_nan, "us": round(us, 2),
        }

    with open(dump_path, "w") as f:
        json.dump(results, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-so")
    ap.add_argument("--dump")
    ap.add_argument("--orig", default="/opt/dsv41-mla/sparse_mla.so")
    ap.add_argument("--cand", default="/dist/sparse_mla.so")
    args = ap.parse_args()
    if args.worker_so:
        run_worker(args.worker_so, args.dump)
        return

    o_json, c_json = "/tmp/mla_orig.json", "/tmp/mla_cand.json"
    subprocess.check_call([sys.executable, __file__, "--worker-so", args.orig, "--dump", o_json])
    subprocess.check_call([sys.executable, __file__, "--worker-so", args.cand, "--dump", c_json])
    orig = json.load(open(o_json))
    cand = json.load(open(c_json))
    print(f"{'case':12s} {'mode':12s} {'orig_us':>9s} {'cand_us':>9s} {'speedup':>8s} {'parity':>8s} {'cg':>6s}")
    all_ok = True
    for k in orig:
        o, c = orig[k], cand[k]
        eq = (o["sha"] == c["sha"]) and not c["nan_or_inf"]
        cg_eq = (c["sha"] == c["sha_cg"])
        if not (eq and cg_eq):
            all_ok = False
        sp = o["us"] / max(c["us"], 1e-6)
        mode = f"ih{o['ih']}/{'F' if o['fused'] else 'S'}"
        print(f"{k:12s} {mode:12s} {o['us']:9.2f} {c['us']:9.2f} {sp:7.3f}x {'PASS' if eq else 'FAIL':>8s} {'OK' if cg_eq else 'FAIL':>6s}")
    if not all_ok:
        print("TRACK_H_PARITY_FAILED", file=sys.stderr)
        sys.exit(1)
    print("TRACK_H_ALL_PARITY_PASSED")


if __name__ == "__main__":
    main()
