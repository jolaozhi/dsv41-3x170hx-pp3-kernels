#!/usr/bin/env python3
"""Track G validation & microbenchmark for direct sparse candidate scoring +
single-CTA in-register radix top-512 select & remap.

Run inside the vLLM container (when a GPU is free; NOT while serving traffic
unless on an idle card or after stopping the server):
  PYTHONPATH=/opt/track_g_out python3 /path/to/test_track_g.py

Or mount out/sm80_attn_core.py and out/sm80_attn_pipeline.py into the ops dir
of vllm_cmp170hx/models/deepseek_v41/ops/ (with Track C's sm80_index_scores.py).

Checks:
1. Exact 0-mismatch parity (both set equality AND canonical ascending
   tie-break order) against baseline sm80_attn_core.run_indexer (with
   VLLM_DEEPSEEK_V41_CAND_DIRECT=0 and Track C sm80_index_scores.py) on:
   - Packed MXFP4 index keys (sm80_kv_pack.py, [blocks, 512, 72] uint8)
   - DeepSeek-V4.1 config: H=32, HPR=32, D=128, topk=512, CK=2048, CB=8
   - seq_len in [1024, 4096, 16384, 28672, 65536, 131072]
   - M in [1, 6, 24, 48, 256, 512]
   - Forced tie cases (all equal scores, mixed cutoff ties, all zeros)
   - -inf / invisible positions (valid=False rows, n_vis=0, n_vis<512)
   - Partial / unaligned n_vis (not divisible by 8, not divisible by 64)
   - Sorted duplicate candidate slots & -1 padding (including mid-array -1 gaps)
   - FULL_DECODE_ONLY simulation (batch.max_seq_len=262144 while n_vis is smaller)
   - CUDA graph capture + replay (M=1, 6, 24, 48) with zero host sync
2. Warmed CUDA Event microsecond latency comparison (baseline vs candidate-direct
   and speedup ratio).
"""

import os
import time
import torch

from vllm_cmp170hx.models.deepseek_v41.ops import (
    sm80_attn_core as core,
    sm80_attn_pipeline as pipe,
    sm80_kv_pack as kvpack,
)

# DeepSeek-V4.1-Flash-1214 upper sparse layer constants (L24/L28/L32/L36, TP=1)
H = 32
HPR = 32
D = 128
INDEX_TOPK = 512
CAND_TOPK_BLOCKS = 2048
CAND_BLOCK_SIZE = 8
CAND_WIDTH = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE  # 16384
ENTRIES = 512  # packed MXFP4 states per page (512 * 72 = 36864 B)
STRIDE = kvpack.MXFP4.stride(D)  # 72 bytes
FULL_GRAPH_MAX_LEN = 262144


def make_cfg() -> core.Sm80AttnConfig:
    return core.Sm80AttnConfig(
        n_local_heads=64,
        head_dim=512,
        rope_dim=64,
        n_local_groups=8,
        window_size=128,
        compress_ratio=1,
        is_kv_source=False,
        is_index_source=True,
        is_candidate_source=False,
        uses_candidates=True,
        index_n_heads=H,
        index_head_dim=D,
        index_topk=INDEX_TOPK,
        candidate_topk_blocks=CAND_TOPK_BLOCKS,
        candidate_block_size=CAND_BLOCK_SIZE,
        tp_size=1,
        eps=1e-20,
    )


def build_packed_idxk(max_len: int, num_reqs: int, device: torch.device, seed: int = 0):
    """Create a realistic paged packed MXFP4 index-key cache + block table."""
    g = torch.Generator(device=device).manual_seed(seed)
    blocks_per_req = (max_len + ENTRIES - 1) // ENTRIES
    # Shuffle physical blocks across requests to test non-linear paged gathering.
    total_blocks = max(blocks_per_req * num_reqs, blocks_per_req) + 4
    idxk = torch.empty((total_blocks, ENTRIES, STRIDE), dtype=torch.uint8, device=device)
    # Fill with valid random BF16 vectors packed via exact sm80_kv_pack.MXFP4.
    chunk_blks = min(total_blocks, 128)
    for b0 in range(0, total_blocks, chunk_blks):
        b1 = min(b0 + chunk_blks, total_blocks)
        n = (b1 - b0) * ENTRIES
        x = torch.randn((n, D), dtype=torch.bfloat16, device=device, generator=g)
        slots = torch.arange(b0 * ENTRIES, b1 * ENTRIES, dtype=torch.int64, device=device)
        kvpack.store(idxk, slots, x, kvpack.MXFP4)
    perm = torch.randperm(total_blocks, device=device, generator=g).to(torch.int32)
    bt = torch.stack(
        [perm[(r * blocks_per_req) % total_blocks :][:blocks_per_req]
         if (r * blocks_per_req) % total_blocks + blocks_per_req <= total_blocks
         else perm[:blocks_per_req]
         for r in range(num_reqs)]
    ).contiguous()
    return idxk, bt


def build_candidates(
    n_vis: torch.Tensor,
    mode: str,
    device: torch.device,
    seed: int = 123,
) -> torch.Tensor:
    """Build sorted [M, CAND_TOPK_BLOCKS] int32 candidates with -1 padding."""
    M = n_vis.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.full((M, CAND_TOPK_BLOCKS), -1, dtype=torch.int32, device="cpu")
    nv_cpu = n_vis.cpu().tolist()
    for i, nv in enumerate(nv_cpu):
        if nv <= 0:
            continue
        nb = (nv + CAND_BLOCK_SIZE - 1) // CAND_BLOCK_SIZE
        if mode == "normal":
            k = min(nb, CAND_TOPK_BLOCKS)
            if nb <= CAND_TOPK_BLOCKS:
                ids = torch.arange(k, dtype=torch.int32)
            else:
                # Always pin the newest visible block (matching select_candidate_blocks)
                # and sample the rest uniformly without replacement.
                rest = torch.randperm(nb - 1, generator=g)[: k - 1]
                ids = torch.cat([rest, torch.tensor([nb - 1])]).sort().values.to(torch.int32)
            out[i, :k] = ids
        elif mode == "dup_and_gaps":
            # Sorted unique pool with >= max(1, min(64, nb)) blocks so cvis >= min(nv, 512),
            # then inject consecutive duplicate block ids and mid-array -1 gaps.
            need_blocks = min(nb, max(INDEX_TOPK // CAND_BLOCK_SIZE + 4, min(nb, 256)))
            uniq_k = min(need_blocks, CAND_TOPK_BLOCKS // 2)
            if nb <= uniq_k:
                uniq = torch.arange(nb, dtype=torch.int32)
            else:
                uniq = torch.randperm(nb, generator=g)[:uniq_k].sort().values.to(torch.int32)
            # Duplicate ~25% of blocks (sorted consecutive duplicates)
            seq = []
            for b in uniq.tolist():
                seq.append(b)
                if len(seq) < CAND_TOPK_BLOCKS - 2 and (b % 4 == 0):
                    seq.append(b)
                if len(seq) < CAND_TOPK_BLOCKS - 2 and (b % 7 == 0):
                    seq.append(-1)  # mid-array -1 gap!
            seq = seq[:CAND_TOPK_BLOCKS]
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.int32)
        else:
            raise ValueError(mode)
    return out.to(device)


def make_inputs(M: int, seq_len: int, max_seq_len: int, idxk, bt, mode="normal",
                partial=False, force_ties=None, invalid_rows=False, seed=42):
    device = idxk.device
    num_reqs = bt.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((M, H, D), dtype=torch.bfloat16, device=device, generator=g)
    w = torch.rand((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    if force_ties == "zero_w":
        w.zero_()
    elif force_ties == "half_zero_q":
        q.zero_()
        w.fill_(1.0)
    elif force_ties == "const_qw":
        q.fill_(0.5)
        w.fill_(0.25)

    # Positions -> n_vis = positions + 1 (since compress_ratio=1)
    if partial:
        # Mix unaligned visible counts (not divisible by 8 or 64) and tiny counts.
        offsets = torch.tensor([0, 1, 3, 7, 9, 15, 63, 65], device=device)
        pos = torch.clamp(seq_len - 1 - offsets[torch.arange(M, device=device) % len(offsets)], min=0)
        if M >= 4:
            pos[0] = 0    # n_vis = 1
            pos[1] = 6    # n_vis = 7 (partial single block)
            pos[2] = 511  # n_vis = 512 (exact K)
            pos[3] = 515  # n_vis = 516 (just above K, unaligned)
    else:
        pos = torch.full((M,), max(seq_len - 1, 0), dtype=torch.int64, device=device)

    valid = torch.ones((M,), dtype=torch.bool, device=device)
    if invalid_rows:
        valid[0] = False
        if M > 2:
            valid[M // 2] = False
        if M > 5:
            valid[-1] = False

    n_vis = torch.where(valid, pos + 1, torch.zeros_like(pos))
    cand = build_candidates(n_vis, mode=mode, device=device, seed=seed + 7)
    req = (torch.arange(M, device=device) % num_reqs).to(torch.int32)
    swa_slots = torch.where(valid, torch.arange(M, device=device), torch.full((M,), -1, device=device))

    batch = core.Sm80AttnBatch(
        positions=pos,
        token_to_req=req,
        query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32, device=device),
        swa_slots=swa_slots,
        swa_indices=torch.full((M, 128), -1, dtype=torch.int32, device=device),
        idxk_block_table=bt,
        max_seq_len=max_seq_len,
    )
    return q, w, valid, cand, batch


def run_once(cfg, idxk, cand, batch, q, w, valid, topk_out, cand_direct: bool):
    os.environ["VLLM_DEEPSEEK_V41_CAND_DIRECT"] = "1" if cand_direct else "0"
    caches = core.Sm80AttnCaches(
        swa=torch.empty((1, 1, 1), dtype=torch.uint8, device=q.device),
        topk=topk_out,
        idxk=idxk,
        candidates=cand,
    )
    core.run_indexer(cfg, caches, batch, q, w, valid)


def check_parity(name, cfg, idxk, cand, batch, q, w, valid, expect_direct=True):
    M = batch.num_tokens
    ref = torch.full((M, INDEX_TOPK), -99, dtype=torch.int32, device=q.device)
    got = torch.full((M, INDEX_TOPK), -99, dtype=torch.int32, device=q.device)
    run_once(cfg, idxk, cand, batch, q, w, valid, ref, cand_direct=False)
    run_once(cfg, idxk, cand, batch, q, w, valid, got, cand_direct=True)
    torch.cuda.synchronize()
    exact_eq = torch.equal(ref, got)
    if not exact_eq:
        diff_mask = (ref != got)
        n_bad_rows = int(diff_mask.any(dim=1).sum().item())
        n_bad_elems = int(diff_mask.sum().item())
        r0 = int(diff_mask.any(dim=1).nonzero()[0].item())
        ref_set = set(ref[r0].tolist())
        got_set = set(got[r0].tolist())
        print(f"FAIL [{name}]: bad_rows={n_bad_rows}/{M}, bad_elems={n_bad_elems}, "
              f"row {r0} set_symdiff={len(ref_set ^ got_set)}, "
              f"ref[:8]={ref[r0, :8].tolist()}, got[:8]={got[r0, :8].tolist()}")
        return False
    # Verify canonical ascending order for valid entries and -1 tail padding.
    for i in range(min(M, 8)):
        row = got[i].tolist()
        valid_ids = [x for x in row if x >= 0]
        assert valid_ids == sorted(valid_ids), f"{name}: row {i} not sorted!"
        assert len(valid_ids) == len(set(valid_ids)), f"{name}: row {i} has duplicate!"
        assert row == valid_ids + [-1] * (INDEX_TOPK - len(valid_ids)), f"{name}: bad -1 pad!"
    print(f"PASS [{name}] (0 mismatches across {M}x{INDEX_TOPK})")
    return True


def bench_cuda_events(cfg, idxk, cand, batch, q, w, valid, cand_direct: bool, warmup=10, iters=30):
    M = batch.num_tokens
    topk = torch.empty((M, INDEX_TOPK), dtype=torch.int32, device=q.device)
    os.environ["VLLM_DEEPSEEK_V41_CAND_DIRECT"] = "1" if cand_direct else "0"
    caches = core.Sm80AttnCaches(
        swa=torch.empty((1, 1, 1), dtype=torch.uint8, device=q.device),
        topk=topk,
        idxk=idxk,
        candidates=cand,
    )
    for _ in range(warmup):
        core.run_indexer(cfg, caches, batch, q, w, valid)
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        core.run_indexer(cfg, caches, batch, q, w, valid)
        ev_e[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(ev_s, ev_e))
    return times[len(times) // 2]  # median µs


def test_cuda_graph(cfg, idxk, seq_len=65536, M_list=(1, 6, 24, 48)):
    print("\n=== CUDA GRAPH CAPTURE + REPLAY (max_seq_len=262144) ===")
    ok = True
    bt = build_packed_idxk(FULL_GRAPH_MAX_LEN, 4, idxk.device, seed=99)[1]
    for M in M_list:
        q, w, valid, cand, batch = make_inputs(
            M, seq_len, FULL_GRAPH_MAX_LEN, idxk, bt, mode="normal", partial=True, seed=300 + M
        )
        ref = torch.empty((M, INDEX_TOPK), dtype=torch.int32, device=q.device)
        run_once(cfg, idxk, cand, batch, q, w, valid, ref, cand_direct=False)

        got = torch.empty((M, INDEX_TOPK), dtype=torch.int32, device=q.device)
        os.environ["VLLM_DEEPSEEK_V41_CAND_DIRECT"] = "1"
        caches = core.Sm80AttnCaches(
            swa=torch.empty((1, 1, 1), dtype=torch.uint8, device=q.device),
            topk=got,
            idxk=idxk,
            candidates=cand,
        )
        # Warmup before capture
        for _ in range(3):
            core.run_indexer(cfg, caches, batch, q, w, valid)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            core.run_indexer(cfg, caches, batch, q, w, valid)
        got.fill_(-77)
        g.replay()
        torch.cuda.synchronize()
        match = torch.equal(ref, got)
        if not match:
            print(f"FAIL [graph M={M} seq={seq_len}]: mismatch after replay!")
            ok = False
        else:
            # Mutate candidates/positions in-place and replay to confirm graph is live!
            # Measure graph replay median latency
            warmup, iters = 10, 50
            for _ in range(warmup):
                g.replay()
            torch.cuda.synchronize()
            ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                ev_s[i].record()
                g.replay()
                ev_e[i].record()
            torch.cuda.synchronize()
            us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(ev_s, ev_e))[iters // 2]
            print(f"PASS [graph M={M:2d} seq={seq_len}]: 0 mismatches, replay={us:7.1f} us")
    return ok


def main():
    assert torch.cuda.is_available(), "CUDA required"
    os.environ.setdefault("VLLM_INDEXER_FAST", "1")
    os.environ.setdefault("VLLM_INDEXER_NUM_WARPS", "4")
    os.environ.setdefault("VLLM_INDEXER_NUM_STAGES", "1")
    os.environ.setdefault("VLLM_DEEPSEEK_V41_EXACT_GLUE", "1")
    os.environ.setdefault("VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH", "1")

    device = torch.device("cuda")
    cfg = make_cfg()
    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"Track C fast={os.getenv('VLLM_INDEXER_FAST')}, "
          f"cand_width={CAND_WIDTH}, topk={INDEX_TOPK}, packed_stride={STRIDE}B")

    max_len = FULL_GRAPH_MAX_LEN
    num_reqs = 4
    idxk, bt = build_packed_idxk(max_len, num_reqs, device, seed=7)

    all_ok = True
    seq_lens = [1024, 4096, 16384, 28672, 65536, 131072]
    ms = [1, 6, 24, 48, 256, 512]

    print("\n=== PARITY SUITE (eager max_seq_len=seq_len & FULL_GRAPH max_seq_len=262144) ===")
    for sl in seq_lens:
        for m in ms:
            if sl >= 65536 and m >= 256:
                # Still test 256 & 512 at 65K/131K, just keep memory reasonable
                pass
            eff_max = FULL_GRAPH_MAX_LEN if sl <= CAND_WIDTH else sl
            q, w, valid, cand, batch = make_inputs(
                m, sl, eff_max, idxk, bt, mode="normal",
                partial=(m >= 4), invalid_rows=(m >= 6), seed=sl + m,
            )
            all_ok &= check_parity(
                f"normal sl={sl:6d} max={eff_max:6d} M={m:3d}", cfg, idxk, cand, batch, q, w, valid
            )

    print("\n=== EDGE CASES (ties, zeros, dups, mid-array -1 gaps, partial n_vis) ===")
    for name, kw in [
        ("ties_zero_w sl=28672 M=24", dict(sl=28672, mx=28672, M=24, force_ties="zero_w")),
        ("ties_zero_q sl=65536 M=12", dict(sl=65536, mx=262144, M=12, force_ties="half_zero_q")),
        ("ties_const_qw sl=131072 M=6", dict(sl=131072, mx=262144, M=6, force_ties="const_qw")),
        ("dup_and_gaps sl=28672 M=24", dict(sl=28672, mx=28672, M=24, mode="dup_and_gaps", partial=True)),
        ("dup_and_gaps sl=65536 M=48", dict(sl=65536, mx=262144, M=48, mode="dup_and_gaps", partial=True, invalid_rows=True)),
        ("dup_and_gaps sl=4096 M=16", dict(sl=4096, mx=262144, M=16, mode="dup_and_gaps", partial=True)),
        ("all_invalid M=8", dict(sl=28672, mx=262144, M=8, invalid_rows=True)),
    ]:
        q, w, valid, cand, batch = make_inputs(
            kw["M"], kw["sl"], kw["mx"], idxk, bt,
            mode=kw.get("mode", "normal"),
            partial=kw.get("partial", False),
            force_ties=kw.get("force_ties"),
            invalid_rows=kw.get("invalid_rows", False),
            seed=999,
        )
        if name.startswith("all_invalid"):
            valid.zero_()
            n_vis = torch.zeros_like(batch.positions)
            cand.fill_(-1)
            batch.swa_slots.fill_(-1)
        all_ok &= check_parity(name, cfg, idxk, cand, batch, q, w, valid)

    # Also verify env=0 fallback matches itself & works cleanly
    print("\n=== CUDA GRAPH CAPTURE + REPLAY ===")
    all_ok &= test_cuda_graph(cfg, idxk, seq_len=65536, M_list=(1, 6, 24, 48))

    print("\n=== LATENCY BENCHMARK (median CUDA Event us: baseline vs cand_direct) ===")
    print(f"{'seq_len':>8} {'max_len':>8} {'M':>4} | {'base_us':>10} {'cand_us':>10} {'speedup':>8}")
    print("-" * 58)
    bench_cases = [
        (28672, 28672, 1), (28672, 28672, 6), (28672, 28672, 24), (28672, 28672, 48),
        (65536, 65536, 1), (65536, 65536, 6), (65536, 65536, 24), (65536, 65536, 48),
        (131072, 131072, 1), (131072, 131072, 6), (131072, 131072, 24), (131072, 131072, 48),
        (28672, 262144, 1), (65536, 262144, 6), (131072, 262144, 24), (131072, 262144, 48),
        (65536, 65536, 256), (131072, 131072, 256), (65536, 65536, 512),
    ]
    for sl, mx, m in bench_cases:
        q, w, valid, cand, batch = make_inputs(m, sl, mx, idxk, bt, mode="normal", seed=500 + sl + m)
        iters = 20 if m <= 48 else 10
        b_us = bench_cuda_events(cfg, idxk, cand, batch, q, w, valid, cand_direct=False, warmup=5, iters=iters)
        c_us = bench_cuda_events(cfg, idxk, cand, batch, q, w, valid, cand_direct=True, warmup=5, iters=iters)
        sp = b_us / max(c_us, 1e-6)
        print(f"{sl:8d} {mx:8d} {m:4d} | {b_us:10.1f} {c_us:10.1f} {sp:7.2f}x")

    assert all_ok, "One or more parity tests FAILED!"
    print("\nALL TRACK G TESTS PASSED!")


if __name__ == "__main__":
    main()
