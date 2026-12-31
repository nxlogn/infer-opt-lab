# LLM Inference Optimization Lab

Personal hands-on lab for LLM inference systems, KV Cache optimization, Triton, and CUDA kernels on a single 8GB consumer GPU (RTX 5070 Laptop GPU, `sm_120`).

## Environment Snapshot (2026-12-31)
- **OS**: WSL2 Ubuntu 24.04 (Windows 11)
- **GPU**: NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, `sm_120`, Driver 616.64)
- **Stack**: Python 3.12.16, PyTorch 2.14.0+cu132 (CUDA 13.2), Triton 3.8.0, vLLM 0.36.0

## Layout
- `smoke_test.py` — 4-part GPU/Triton/vLLM smoke test
- `weekly/` — weekly progress logs
- `experiments/` — reproducible benchmarks, baselines, and CUDA/Triton labs
- `notes/` — source code reading & paper notes

## Quick Start
```bash
cd ~/projects/infer-opt
source .venv/bin/activate
python smoke_test.py
```
