# RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention

[![arXiv](https://img.shields.io/badge/arXiv-2607.21927-b31b1b.svg)](https://arxiv.org/abs/2607.21927)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20476759.svg)](https://doi.org/10.5281/zenodo.20476759)
[![Code Ocean](https://img.shields.io/badge/Code%20Ocean-Capsule-blue)](https://doi.org/10.24433/CO.0351350.v1)
[![Release](https://img.shields.io/badge/Release-V4.0-green)](RELEASE_NOTES_V4.md)

> [!NOTE]
> **RIS-Kernel** is the concrete systems-level implementation and continuation of the original **RIS (Reduced Interaction Sampling)** framework. While theoretical foundations, mathematical proofs, and initial simulations are established in the [RIS Repository](https://github.com/santosardr/ris) (theory), this repository delivers the production-scale inference engine (practice).

This repository contains the official implementation of **RIS-Kernel Release V4**, a model-agnostic sparse attention inference engine that runs massive context windows (64k–128k+ tokens) across model scales from 1.5B to 32B parameters on both **GPU-accelerated** and **commodity CPU** hardware.

---

## 📢 What's New in Release V4

- **Multi-Scale Model Support (1.5B to 32B)**: Out-of-the-box support for `Qwen2.5-32B`, `Qwen2.5-Coder-32B`, `Qwen2.5-14B`, `Qwen2.5-7B`, `Qwen2.5-1.5B`, and `TinyLlama-1.1B`.
- **128k Native Context & Dynamic Auto-RoPE**: Automated resolution of native positional limits (128k for Qwen 2.5) with zero RoPE scaling overhead when within native bounds.
- **Streaming Chunked Prefill (`chunked_prefill`)**: Ingests massive long contexts (32k, 64k, 87k+ tokens) in 1,024-token streaming blocks, capping peak CPU RAM consumption at ~1.8 GB (1.5B) and ~7.6 GB (32B).
- **Memory-Efficient Generation Map Bypass (`--bypass_gen_map`)**: Reduces static RAM usage by ~3.0 GB during prompt/QA evaluation sessions.
- **Schema-Aware Batch QA Processing**: Evaluates open-ended generative QA and discriminative multiple-choice QA with isolated per-question KV-cache state cropping (`DynamicCache.crop`).
- See [RELEASE_NOTES_V4.md](RELEASE_NOTES_V4.md) for full details.

---

## 📖 Abstract

> Full self-attention in large language models scales as $O(N^2)$, limiting long-context document analysis to 65,536 tokens and requiring costly GPU clusters. The Reduced Interaction Sampling (RIS) inference engine addresses this constraint as a model-agnostic architecture. Without modifying weights, RIS reduces self-attention complexity to $O(N \log N)$ using sparse stochastic geometry that fits within commodity memory limits. We validate RIS on Qwen2-1.5B-Instruct across two regimes. In controlled evaluations at 32,768 tokens (where native dense attention serves as the upper bound), RIS-Stochastic at 1% density and 70 ensemble seeds achieves 75.00% accuracy, outperforming the native dense baseline (71.88%), while RIS-Stochastic at 5% density and 10 seeds matches it (71.88%). This demonstrates that sparse attention acts as a regularizer: low density (1%) over multiple seeds filters out sequence-level noise, whereas higher density (5%) reintroduces distractor noise. Under the tightest budget, RIS-Structural reaches 68.75% accuracy at 1% density with just 10 seeds, recovering 75% of the contextual gap relative to the zero-context floor (59.38%). At 65,536 tokens, where dense attention triggers out-of-memory faults, RIS yields retrieval gains of up to 14.06 percentage points over the zero-context floor (51.56%). All evaluations run on commodity, unaccelerated CPU servers (16–128 GB of RAM), demonstrating that long-context LLM inference is feasible on standard academic hardware without GPU acceleration.

---

## ⚡ Hardware & GPU Acceleration Compatibility

While RIS-Kernel was engineered CPU-first to prove unaccelerated viability on commodity academic servers, **it is fully compatible with GPU environments (CUDA / PyTorch GPU) out-of-the-box** without requiring custom kernel compilation:

- **75% VRAM Footprint Reduction**: At 40,000 tokens, standard dense attention requires **36.2 GB VRAM** (causing CUDA OOM on standard 15 GB GPUs). RIS-Kernel drops peak VRAM to **~9.4 GB VRAM**, allowing 40k+ context windows to fit easily on single consumer or free cloud GPUs (e.g., NVIDIA T4 15 GB on Google Colab / Kaggle).
- **High-Speed GPU Generation**: Running on GPU boosts generation throughput to **multiple tokens per second**, combining $O(N \log N)$ memory savings with hardware acceleration.
- **CPU Execution**:
  - **1.5B Models (Qwen2 / TinyLlama)**: 16 GB – 32 GB RAM is sufficient for 32k/64k token sessions.
  - **32B Models (Qwen2.5-32B)**: 64 GB – 128 GB RAM recommended for 64k–128k token sessions.
  - **NUMA Acceleration**: On multi-socket Xeon servers, use `numactl --interleave=all` and `--threads 8` to maximize memory bandwidth.

---

## 🛠️ Key Components

- [ris_attention.py](file:///home/anderson/repos/riskernel/scripts/ris_attention.py): Core implementation of Reduced Interaction Sampling sparse attention geometry.
- [inference_ris_v4.py](file:///home/anderson/repos/riskernel/scripts/inference_ris_v4.py): Production inference engine with multi-scale model support (1.5B to 32B), streaming prefill, schema-aware batch QA, and GPU/CPU auto-dispatch.
- [sample_qa_open_ended.json](file:///home/anderson/repos/riskernel/scripts/benchmark/sample_qa_open_ended.json): Reference dataset with 10 open-ended scientific questions.
- [sample_qa_multiple_choice.json](file:///home/anderson/repos/riskernel/scripts/benchmark/sample_qa_multiple_choice.json): Reference dataset with 10 multiple-choice questions (balanced A–E options).

---

## 🚀 Getting Started

### 1. Installation

#### PyTorch GPU (CUDA):
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

#### PyTorch CPU-only:
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
```

### 2. Download Models
```bash
python download_model.py
```

### 3. Run Long-Context Inference (Release V4)

#### Example A: Qwen2.5-32B Large Model Execution (CPU / NUMA Accelerated)
```bash
numactl --interleave=all python code/scripts/inference_ris_v4.py \
  --model_class qwen2.5-32b \
  --window 87040 \
  --density 0.02 \
  --n_seeds 70 \
  --temp 0.0 \
  --repetition_penalty 1.0 \
  --bypass_gen_map \
  --context_files data/genppi.txt,data/aom.txt,data/ajinshanensis.txt,data/meta.txt \
  --prompt_file code/scripts/benchmark/sample_qa_open_ended.json \
  --output_file results/output_responses.txt
```

#### Example B: Qwen2 (1.5B) Fast GPU / CPU Benchmark Sweep
```bash
python code/scripts/inference_ris_v4.py \
  --model_class qwen2 \
  --window 32768 \
  --density 0.01 \
  --n_seeds 70 \
  --bypass_gen_map \
  --context_files data/genppi.txt,data/aom.txt \
  --prompt_file code/scripts/benchmark/sample_qa_multiple_choice.json \
  --output_file results/benchmark_results.csv
```

#### Key Arguments:
- `--model_class`: Model alias (`qwen2.5-32b`, `qwen2.5-coder-32b`, `qwen2.5-14b`, `qwen2.5-7b`, `qwen2`, `tinyllama`).
- `--window`: Context window size in tokens.
- `--density`: Active attention density fraction (e.g., `0.01` for 1%, `0.02` for 2%).
- `--n_seeds`: Number of stochastically projected masks to ensemble.
- `--bypass_gen_map`: Bypasses token-by-token decoding index map allocation to save ~3 GB static RAM.
- `--prompt_file`: Path to prompt file or batch QA JSON dataset.
- `--output_file`: Destination file for generated text responses or CSV metrics.

---

## 📄 License & Citation

The code is available under the MIT License. If you use this work, please cite the official arXiv paper:

```bibtex
@misc{santos2026riskernelmodelagnosticarchitecturelongcontext,
      title={RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention}, 
      author={Anderson R. Santos},
      year={2026},
      eprint={2607.21927},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.21927}, 
}
```
