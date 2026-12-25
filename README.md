# Triton Kernels

Custom GPU kernels written in OpenAI Triton, tested and benchmarked against PyTorch on an **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB)**.

## Install

```bash
pip install git+https://github.com/Khushi-Roy-123/Triton.git
```

## Usage

```python
from kernels import add, softmax, matmul, seeded_dropout, layernorm, triton_attention
```

## Results

| Kernel | Key Result (Triton vs PyTorch) | What I Built / Improved |
| --- | --- | --- |
| **Vector Addition** | **251.7 vs 207.5 GB/s** (+21%) at 134M elements (both peak ~264 GB/s) | Masked 1D grid kernel for arbitrary lengths |
| **Fused Softmax** | **233.3 vs 113.8 GB/s** (2.05×) at `N=2560` (`M=4096`) | Fused into 1 read + 1 write instead of multiple DRAM passes; occupancy-based grid sizing |
| **Matmul (FP16)** | **19.51 vs 16.81 TFLOPS** (+16%) at `2560³`; **19.30 vs 15.65 TFLOPS** (+23%) at `3584³` | Tiled kernel with FP32 accumulation, group-major PID ordering for cache reuse, and autotuning |
| **Seeded Dropout** | **227.6 vs 189.3 GB/s** (+20%) at 524K; PyTorch leads 1M–67M (254.0 vs 234.2 GB/s at 8.4M) | Regenerates mask on the fly from seed using `tl.rand`, no mask saved to DRAM |
| **LayerNorm Backward** | **227.4 vs 144.0 GB/s** (1.58×) at `N=3072`; **177.4 vs 105.6 GB/s** (1.68×) at `N=14848` | Custom `torch.autograd.Function` with forward/backward kernels and spin-lock partial reductions |
| **FlashAttention (Fwd)** | **4.27 vs 2.75 TFLOPS** (1.55×) at `4608`; **4.23 vs 2.32 TFLOPS** (1.82×) at `2560` | Beats PyTorch SDPA at all 16 tested sizes (512–8192); online softmax with `tl.exp2` |
| **FlashAttention (Bwd)** | **3.26 vs 2.43 TFLOPS** (1.34×) at `8192` | Beats PyTorch SDPA at 15 of 16 tested sizes; recomputes attention blocks instead of storing `N×N` |

## Benchmark Plots

| Vector Addition | Fused Softmax |
| :---: | :---: |
| ![Vector Addition](benchmarks/vector-add-performance.png) | ![Fused Softmax](benchmarks/softmax-performance.png) |

| Matmul (FP16) | Seeded Dropout |
| :---: | :---: |
| ![Matmul](benchmarks/matmul-performance.png) | ![Dropout](benchmarks/dropout-performance.png) |

| LayerNorm Backward | FlashAttention Forward |
| :---: | :---: |
| ![LayerNorm Backward](benchmarks/layer-norm-backward.png) | ![FlashAttention Forward](benchmarks/attention-performance-fwd.png) |

| FlashAttention Backward |
| :---: |
| ![FlashAttention Backward](benchmarks/attention-performance-bwd.png) |

