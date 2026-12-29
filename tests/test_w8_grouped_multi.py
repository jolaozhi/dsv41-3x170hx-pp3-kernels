#!/usr/bin/env python3
"""Bit-exact GPU parity & CUDA-graph microbenchmark for Patch 03 (multi-suh wo_a)."""
import argparse
import importlib.util
import os
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="/dist/exl3_i8_lab.so")
    ap.add_argument("--dense-w8", default="/dist/dense_w8.py")
    args = ap.parse_args()

    os.environ["VLLM_EXL3_DENSE_W8_DECODE"] = "1"
    os.environ["VLLM_EXL3_DENSE_W8_GROUPED"] = "1"
    os.environ["VLLM_EXL3_DENSE_W8_GROUPED_ACT"] = "1"
    os.environ["VLLM_EXL3_DENSE_W8_GROUPED_MAX_M"] = "72"
    os.environ["VLLM_EXL3_DENSE_W8_HIGHM_MODE"] = "chunk"

    torch.ops.load_library(args.lib)
    spec = importlib.util.spec_from_file_location("dw8_patched", args.dense_w8)
    dw8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dw8)
    dw8._libs = True

    from vllm import _custom_ops as ops

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(20261229)
    g, n, k = 8, 1024, 4096
    w8s = [torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device, generator=gen).contiguous() for _ in range(g)]
    sws = [(torch.rand((n,), dtype=torch.float32, device=device, generator=gen) * 0.05 + 1e-4).contiguous() for _ in range(g)]
    # 8 DISTINCT suh vectors (matching non-shared-suh A4NX 2.34 bpw wo_a)
    suhs = [(torch.randn((k,), dtype=torch.float32, device=device, generator=gen) * 0.02).to(torch.float16).contiguous() for _ in range(g)]
    assert not torch.equal(suhs[0], suhs[1])
    assert dw8.prebuild_group_tables_multi(w8s, sws, suhs) is not None

    print(f"{'T':>4s} | {'base_us':>9s} | {'multi_us':>9s} | {'speedup':>8s} | {'parity':>10s}")
    for t in [1, 2, 4, 6, 12, 16, 18, 24, 30, 36, 42, 48, 60, 64, 72]:
        x = torch.randn((t, g, k), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        if t in (6, 24, 48, 72):
            x[0, 3, :8] = 500.0  # 1000x outlier channel check

        def ref_fn():
            out = torch.empty((t, g * n), dtype=torch.bfloat16, device=device)
            for i in range(g):
                xi = x[:, i].contiguous()
                xq = torch.empty((t, k), dtype=torch.int8, device=device)
                sx = torch.empty((t,), dtype=torch.float32, device=device)
                if t <= 16:
                    torch.ops.exl3_i8_lab.act_int8_dec(xi, suhs[i], xq, sx)
                    o = torch.empty((t, n), dtype=torch.bfloat16, device=device)
                    torch.ops.exl3_i8_lab.w8_decode_mm(o, xq, w8s[i], sx, sws[i])
                else:
                    torch.ops.exl3_i8_lab.act_int8(xi, suhs[i], xq, sx)
                    o = ops.cutlass_scaled_mm(xq, w8s[i].t(), sx.view(-1, 1), sws[i].view(1, -1), torch.bfloat16)
                out[:, i * n : (i + 1) * n].copy_(o)
            return out

        ref = ref_fn()
        got = dw8._w8_grouped_multi(x, w8s, sws, suhs)
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), f"Bit mismatch at T={t}"

        if t in (6, 24, 48, 72):
            gr, gm = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            ref_fn()
            dw8._w8_grouped_multi(x, w8s, sws, suhs)
            torch.cuda.synchronize()
            with torch.cuda.graph(gr):
                rr = ref_fn()
            with torch.cuda.graph(gm):
                gg = dw8._w8_grouped_multi(x, w8s, sws, suhs)
            gr.replay()
            gm.replay()
            torch.cuda.synchronize()
            assert torch.equal(rr.view(torch.int16), gg.view(torch.int16)), f"CG mismatch at T={t}"
            iters = 30
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                gr.replay()
            e1.record()
            torch.cuda.synchronize()
            bu = e0.elapsed_time(e1) * 1000.0 / iters
            e0.record()
            for _ in range(iters):
                gm.replay()
            e1.record()
            torch.cuda.synchronize()
            mu = e0.elapsed_time(e1) * 1000.0 / iters
            print(f"{t:4d} | {bu:9.2f} | {mu:9.2f} | {bu / mu:7.2f}x | PASS (CG)")
        else:
            print(f"{t:4d} |       -   |       -   |      -   | PASS")

    print("ALL_W8_GROUPED_MULTI_TESTS_PASSED")


if __name__ == "__main__":
    main()
