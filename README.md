# vllm-from-scratch

A from-scratch implementation of vLLM-style LLM inference, runnable on a free Colab T4 GPU.

Built as a learning project and portfolio piece — every component is implemented in pure PyTorch with no vLLM dependency.

## What's Implemented

**Model**
- Transformer with RMSNorm, SwiGLU MLP, GQA, RoPE (precomputed cos/sin)
- Tested on SmolLM2-135M weights (LLaMA architecture)

**Inference Engine**
- `BlockAllocator`: free-list O(1) alloc/free, CoW-ready block metadata
- `Scheduler`: waiting/running queues, prefill-priority scheduling, decode-time block allocation, preemption via offload
- `ModelRunner`: prefill/decode separation, PagedAttention (gather + reshape), top-k/top-p/greedy sampling
- `Engine`: continuous batching loop, per-request `max_generated_tokens`, EOS stopping

**Metrics**
- TTFT, TPOT, E2E latency, queue time, processing time, overall throughput

## Quick Start

Open the Colab notebook and run all cells. No local setup required — runs on a free T4 GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xing7code/vllm-from-scratch/blob/main/vllm_from_scratch.ipynb)

The notebook will:
1. Install dependencies
2. Load SmolLM2-135M weights from HuggingFace
3. Run a benchmark on 1000 ShareGPT prompts
4. Report latency metrics

## Benchmark Results

Evaluated on 1000 ShareGPT prompts (max prompt len 512, max generated tokens 512) on a single T4 GPU.

### Throughput vs Batch Size

| max_parallel_requests | num_blocks | overall_throughput | tpot  | ttft  |
|-----------------------|------------|--------------------|-------|-------|
| 16                    | 2048       | 365 toks/sec       | 0.05s | 0.10s |
| 32                    | 4096       | 561 toks/sec       | 0.06s | 0.24s |
| 64                    | 8192       | 570 toks/sec       | 0.12s | 1.00s |

**Optimal config: `max_parallel_requests=32`** — throughput plateaus beyond this point due to HBM bandwidth saturation, while latency degrades.

### Key Findings

- **16→32 requests**: +54% throughput, compute utilization improvement
- **32→64 requests**: +1.7% throughput, HBM bandwidth becomes the bottleneck
- `num_blocks` is not the bottleneck — actual block usage is well below worst-case estimates due to short output lengths in ShareGPT
- Decode phase is memory-bandwidth-bound; this is the motivation for fused kernels like FlashAttention

## Planned
- [ ] Chunked prefill
- [ ] Prefix caching

## Related

[llm-train-systems](https://github.com/xing7code/llm-train-systems) — from-scratch PyTorch implementations of LLM training infrastructure (DDP, ZeRO, TP/SP/CP/PP, MoE with Expert Parallelism)
