# RIS-Kernel Release V4: Multi-Scale LLM Support (1.5B to 32B), 128k Native Context & Streaming Chunked Prefill

We are thrilled to announce **RIS-Kernel Release V4**, a major systems-level release that expands the Reduced Interaction Sampling sparse attention engine across multi-scale large language models, unlocks native 128k context windows, introduces streaming prefill for ultra-low memory footprints, and delivers full GPU/CUDA compatibility alongside commodity CPU acceleration.

---

## 🌟 Major Highlights & New Capabilities

### 1. GPU Acceleration, Multi-GPU Parallelism & VRAM Optimization
- **Seamless GPU Compatibility**: While engineered CPU-first, RIS-Kernel is fully compatible out-of-the-box with PyTorch GPU (CUDA) without needing custom C++/CUDA kernel compilation.
- **Native Multi-GPU Execution (`device_map="auto"`)**: Automatically detects multi-GPU hardware environments (`torch.cuda.device_count() > 1`) and balances model layers across all available GPUs.
- **Layer-Wise KV-Cache Routing**: Prevents PyTorch tensor device mismatch errors (`wrapper_CUDA_cat`) during `DynamicCache` updates by dynamically routing each layer's KV-cache to its corresponding model layer GPU.
- **CPU Geometry Precomputation**: Offloads initial RIS sparse attention geometry (`_MASTER_RIS_MASK` and stochastic indices) creation to System CPU RAM (`device='cpu'`), eliminating 1.5 GB VRAM initialization spikes on GPU 0.
- **75% VRAM Footprint Reduction**: Drops peak VRAM footprint at 40,000 tokens from **36.2 GB down to ~9.4 GB**, enabling 40k+ context windows to run smoothly on single 15 GB GPUs (such as NVIDIA T4 on Google Colab or Kaggle) or multi-GPU environments.
- **Extended Response Window**: Expands maximum generation length (`max_new_tokens = 1500`) to support long, detailed multi-paragraph scientific responses.
- **High Throughput**: Delivers generation speeds of **multiple tokens per second** on GPU while maintaining $O(N \log N)$ sparse memory bounds.

### 2. Multi-Scale Model Architecture Support (1.5B to 32B)
Release V4 extends RIS-Kernel beyond compact PoC models to full-scale 32-billion parameter LLMs. The engine natively supports:
- **Qwen2.5-32B-Instruct** (`--model_class qwen2.5-32b`)
- **Qwen2.5-Coder-32B-Instruct** (`--model_class qwen2.5-coder-32b`)
- **Qwen2.5-14B-Instruct** (`--model_class qwen2.5-14b`)
- **Qwen2.5-7B-Instruct** (`--model_class qwen2.5-7b`)
- **Qwen2-1.5B-Instruct** (`--model_class qwen2`)
- **TinyLlama-1.1B-Chat** (`--model_class tinyllama`)

### 3. 128k Native Context & Automated RoPE Scaling
- **Native Context Limit Resolution**: Automatically resolves native positional boundaries ($131,072$ tokens for Qwen 2.5 3B+ models; $32,768$ tokens for 1.5B; $2,048$ for TinyLlama).
- **Zero-Overhead Native RoPE**: When input context fits within native positional limits, linear/yarn RoPE scaling is automatically bypassed to eliminate unnecessary trigonometric interpolation overhead.

### 4. Streaming Chunked Prefill (`chunked_prefill`)
- **Ultra-Low Memory Ingestion**: Processes massive context documents (32k, 64k, 87k+ tokens) in streaming 1,024-token chunks into the KV-cache.
- **CPU RAM Optimization**: Caps peak memory consumption during 32k/64k prefill at ~1.8 GB RAM for 1.5B models and ~7.6 GB RAM for 32B models, completely eliminating dense $O(N^2)$ memory spikes on commodity CPU servers.

### 5. Schema-Aware Batch QA Execution Engine
- **Open-Ended Scientific QA**: Native execution of open-ended question lists with short text generation, post-processing, and in-place per-question KV-cache state resetting (`DynamicCache.crop`).
- **Discriminative Multiple-Choice QA**: Single-token logit scoring for option choices (`A/B/C/D/E`) with in-place KV-cache resetting.
- **Empirical Validation (100% Accuracy on Commodity 16GB CPU Server)**: Benchmarked on `Qwen2-1.5B-Instruct` across 4 full-length academic papers (`genppi.txt`, `meta.txt`, `aom.txt`, `ajinshanensis.txt`) in `--dtype bfloat16` at 32k window:
  - **Discriminative MC QA**: Achieved **100.0% accuracy (10/10)** across all choices (A–E) with logit confidence up to **99.96%**.
  - **Open-Ended QA**: Accurately extracted complex biochemical terminology (*MCR complex*, *ANME-2*, *Tetragonisca angustula*, *Random Forest*, *WGP centrality*).
  - **Memory & Speed**: Executed within ~280 MB RAM footprint post KV-cache restoration on a 16 GB CPU-only server without GPU acceleration.
- **Sample Datasets Included**: Includes two standardized reference datasets in `code/scripts/benchmark/`:
  - `sample_qa_open_ended.json` (10 open-ended scientific questions).
  - `sample_qa_multiple_choice.json` (10 multiple-choice questions with balanced correct options A–E).

### 6. Dynamic Attention Mask Safeguards & Module Isolation (v4)
- **Dynamic Boundary Safeguards**: `ris_attention_v4.py` dynamically handles edge cases where context + system template tokens exceed nominal window boundaries (`kv_seq_len > window`), preventing dimension mismatch exceptions (`RuntimeError`) during attention evaluation.
- **Strict v3 / v4 Architecture Isolation**: Fully isolates `inference_ris_v4.py` and `ris_attention_v4.py` from legacy v3 modules (`inference_ris_v3.py` / `ris_attention.py`), guaranteeing zero regression for legacy scripts.

### 7. Multi-Socket NUMA Memory Acceleration
- Native integration patterns for `numactl --interleave=all` and multi-threaded CPU execution (`--threads 8`), maximizing memory bandwidth on multi-socket Xeon servers.

---

## 🚀 Quick Start Example (Release V4)

```bash
# Activate virtual environment
source venv/bin/activate

# Execute long-context batch QA inference on Qwen2-1.5B-Instruct using bfloat16 precision
numactl --interleave=all python code/scripts/inference_ris_v4.py \
  --model_name Qwen/Qwen2-1.5B-Instruct \
  --window 32768 \
  --dtype bfloat16 \
  --density 0.01 \
  --n_seeds 70 \
  --temp 0.0 \
  --repetition_penalty 1.0 \
  --context_files code/scripts/data/genppi.txt,code/scripts/data/aom.txt,code/scripts/data/ajinshanensis.txt,code/scripts/data/meta.txt \
  --prompt_file code/scripts/benchmark/sample_qa_multiple_choice.json \
  --output_file results/output_responses_mc.csv
```

---

## 📄 Official Citation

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
