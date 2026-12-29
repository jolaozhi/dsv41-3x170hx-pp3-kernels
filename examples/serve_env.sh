# Add these environment variables to docker/serve.sh (from AlexBrandes/cmp170hx-deepseek-v41-flash)

# Patch 02: Fast IEEE-754 MXFP4 e2m1 ALU indexer scoring (bit-exact)
export VLLM_INDEXER_FAST=1
export VLLM_INDEXER_NUM_WARPS=4
export VLLM_INDEXER_NUM_STAGES=1

# Patch 03: Multi-suh fused grouped wo_a up to M=72 (bit-exact; keeps single dense linears at M<=16)
export VLLM_EXL3_DENSE_W8_DECODE=1
export VLLM_EXL3_DENSE_W8_GROUPED_ACT=1
export VLLM_EXL3_DENSE_W8_HIGHM_MODE=chunk
export VLLM_EXL3_DENSE_W8_GROUPED_MAX_M=72
export VLLM_EXL3_DENSE_W8_DECODE_MAX_M=16

# Patch 04: Direct sparse candidate scoring + single-CTA in-register top-512 remap on L24/28/32/36
export VLLM_DEEPSEEK_V41_CAND_DIRECT=1
