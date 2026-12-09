# 15-442/642 Machine Learning Systems: Assignment 2

Schedule and auto-tune a fused `ReLU(A @ B) + C` kernel with TVM TensorIR on an NVIDIA GPU.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a CUDA 12 toolkit (`libcudart.so.12`, `nvcc`) on the host.

```shell
uv sync
uv run marimo edit main.py
```

## Layout

- `main.py`: the assignment notebook (marimo).
- `gemm_relu_add.py`: the operator and `manual_schedule` (hand-in).
- `trace_submission.py`: the `apply_trace` function from auto-tuning (hand-in).
- `auto_tuning.py`, `evaluate.py`: tuning and grading scripts.
- `feedback.txt`: hand-in.
