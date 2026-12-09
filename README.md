# 15-442/642 Machine Learning Systems: Assignment 2

Schedule and auto-tune a fused `ReLU(A @ B) + C` kernel with TVM TensorIR on an NVIDIA GPU.

## Setup

Requires [uv](https://docs.astral.sh/uv/), an NVIDIA GPU, and a CUDA 13 toolkit (on Arch: `pacman -S cuda`, installed to `/opt/cuda`).

```shell
uv sync
export PATH=/opt/cuda/bin:$PATH CUDA_PATH=/opt/cuda LD_LIBRARY_PATH=/opt/cuda/lib64
uv run marimo edit main.py
```

The TVM wheel (`mlc-ai-cu130` 0.20.0) comes from the mlc.ai index, and `apache-tvm-ffi` is pinned to 0.1.10 to match it. The nightly wheels segfault on kernel launch with CUDA 13.5. The course's original TVM predates this wheel, so the code uses the newer `s_tir` and `tirx` names.

## Layout

- `main.py`: the assignment notebook (marimo).
- `gemm_relu_add.py`: the operator and `manual_schedule` (hand-in).
- `trace_submission.py`: the `apply_trace` function from auto-tuning (hand-in).
- `auto_tuning.py`, `evaluate.py`: tuning and grading scripts.
- `feedback.txt`: hand-in.
