# vllm-from-scratch

A from-scratch PyTorch implementation of core vLLM serving ideas: paged KV cache, continuous batching, chunked prefill, and request scheduling.

Built as a systems-focused learning project and portfolio piece. Runs on a Colab T4 GPU and reaches ~890 tok/s on `HuggingFaceTB/SmolLM2-135M-Instruct` with `fp16` inference.

## Highlights

- Implemented a mini vLLM-style inference engine in pure PyTorch, without using `vLLM`
- Supports paged KV cache, continuous batching, chunked prefill, and top-k / top-p / greedy sampling
- Added `fp16` inference on T4 with fp32-stable softmax and fp32 RMSNorm accumulation
- Benchmarked throughput/latency tradeoffs across scheduler and memory configurations
- Reached ~890 tok/s on a single Colab T4 GPU

## What’s Implemented

**Model**
- LLaMA-style Transformer
- RMSNorm
- SwiGLU MLP
- GQA (grouped query attention)
- RoPE with precomputed cos/sin buffers
- Naive PagedAttention: KV written into paged blocks via `block_table`, then gathered back for attention

**Inference Engine**
- `BlockAllocator`: free-list O(1) block allocation/free
- `Scheduler`: waiting/running queues, FIFO prefill admission, chunked prefill support, decode-time block growth, recompute-style preemption fallback
- `ModelRunner`: builds `inputs`, `positions`, `cu_seqlens`, and `block_table` per step
- `Engine`: continuous batching loop, stop-token handling, per-request latency tracking

**Precision / Sampling**
- Greedy decoding
- Top-k sampling
- Top-p sampling
- `fp16` inference on T4
- fp32 softmax and fp32 RMSNorm accumulation for numerical stability

**Metrics**
- TTFT
- TPOT
- Queue time
- Processing time
- Overall throughput

## Benchmark Results

Evaluated on ShareGPT prompts (max prompt length 512, max generated tokens 512) on a single Colab T4 GPU using `fp16`.

| num_blocks | max_parallel_requests | prefill_chunk | HBM usage | TTFT (s) | TPOT (s) | Queue time (s) | Processing time (s) | Throughput (tok/s) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 64 | None | 6.4 / 15.0 GB | 0.31 | 0.11 | 104.15 | 29.68 | 747.06 | Baseline without chunked prefill |
| 4096 | 64 | 64 | 2.6 / 15.0 GB | 0.23 | 0.12 | 109.61 | 32.91 | 682.94 | Chunk too small, lowest throughput |
| 4096 | 64 | 128 | 3.0 / 15.0 GB | 0.19 | 0.11 | 96.30 | 29.37 | 754.71 | Better than no chunking |
| 4096 | 64 | 256 | 4.0 / 15.0 GB | 0.21 | 0.10 | 94.07 | 28.05 | 779.92 | Best result at parallel=64 |
| 4096 | 96 | 256 | 4.9 / 15.0 GB | 0.33 | 0.15 | 80.96 | 41.02 | 811.75 | Higher throughput, latency starts rising |
| 4096 | 128 | 256 | 5.9 / 15.0 GB | 0.47 | 0.19 | 69.27 | 51.82 | 836.99 | Good balance point |
| 4096 | 160 | 256 | 6.8 / 15.0 GB | 0.65 | 0.22 | 55.81 | 59.45 | 866.55 | Best practical throughput so far |
| 8192 | 256 | 256 | 11.1 / 15.0 GB | 0.76 | 0.36 | 133.28 | 99.42 | 890.45 | Near throughput ceiling; latency degrades sharply |

### Key Findings

- Chunked prefill helps, and `prefill_chunk=256` is the strongest setting in the current sweep
- Increasing `max_parallel_requests` improves throughput and reduces queue time, but hurts TTFT and TPOT
- `num_blocks=4096` is sufficient for most tested settings; moving to `8192` gives only marginal throughput gains
- Best balanced point so far: `4096 / 128 / 256`
- Best practical throughput point so far: `4096 / 160 / 256`
- Current throughput ceiling on T4 + fp16 for this implementation is around `890 tok/s`

## Quick Start

Open the Colab notebook and run all cells.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xing7code/vllm-from-scratch/blob/main/vllm_from_scratch.ipynb)

The notebook will:
1. Install dependencies
2. Load `SmolLM2-135M-Instruct` weights from Hugging Face
3. Run a ShareGPT benchmark
4. Report latency / throughput metrics
5. Show generated outputs for qualitative inspection

## Why This Project

This project was built to understand the systems side of LLM serving from first principles rather than relying on production libraries as a black box.

The focus is not just model inference, but the infrastructure around it:
- how paged KV cache works
- how continuous batching improves throughput
- how scheduler policy affects TTFT / TPOT / queue time
- how chunked prefill changes the latency-throughput tradeoff
- how mixed precision affects stability and performance on real hardware

## Planned

- [ ] Prefix caching
- [ ] Better preemption / offload policy
- [ ] Skip sampling on non-final prefill chunks
- [ ] Closer parity with Hugging Face attention implementation
- [ ] Fused / FlashAttention-style kernels

## Related

[llm-train-systems](https://github.com/xing7code/llm-train-systems) — from-scratch PyTorch implementations of LLM training infrastructure (DDP, ZeRO, TP/SP/CP/PP, MoE with Expert Parallelism)
