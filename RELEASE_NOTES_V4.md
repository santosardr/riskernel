# RIS-Kernel Release V4: Multi-Scale LLM Support (1.5B to 32B), 128k Native Context & Streaming Chunked Prefill

We are thrilled to announce **RIS-Kernel Release V4**, a major systems-level release that expands the Reduced Interaction Sampling sparse attention engine across multi-scale large language models, unlocks native 128k context windows, introduces streaming prefill for ultra-low memory footprints, and delivers full GPU/CUDA compatibility alongside commodity CPU acceleration.

---

## 🌟 Major Highlights & New Capabilities

### 1. GPU Acceleration & 75% VRAM Reduction
- **Seamless GPU Compatibility**: While engineered CPU-first, RIS-Kernel is fully compatible out-of-the-box with PyTorch GPU (CUDA) without needing custom C++/CUDA kernel compilation.
- **75% VRAM Footprint Reduction**: Drops peak VRAM footprint at 40,000 tokens from **36.2 GB down to ~9.4 GB**, enabling 40k+ context windows to run smoothly on single 15 GB GPUs (such as NVIDIA T4 on Google Colab or Kaggle).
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

### 5. Generation Map Bypass (`--bypass_gen_map`)
- Introduces the `--bypass_gen_map` CLI flag to bypass pre-computing token-by-token decoding maps (`_ACTIVE_INDEX_MAP`) during non-autoregressive prompt evaluation sessions, saving **~3.0 GB of static RAM**.

### 6. Schema-Aware Batch QA Execution Engine
- **Open-Ended Scientific QA**: Native execution of open-ended question lists with short text generation, post-processing, and in-place per-question KV-cache state resetting (`DynamicCache.crop`).
- **Discriminative Multiple-Choice QA**: Single-token logit scoring for option choices (`A/B/C/D/E`) with in-place KV-cache resetting.
- **Sample Datasets Included**: Includes two standardized reference datasets in `code/scripts/benchmark/`:
  - `sample_qa_open_ended.json` (10 open-ended scientific questions).
  - `sample_qa_multiple_choice.json` (10 multiple-choice questions with balanced correct options A–E).

### 7. Multi-Socket NUMA Memory Acceleration
- Native integration patterns for `numactl --interleave=all` and multi-threaded CPU execution (`--threads 8`), maximizing memory bandwidth on multi-socket Xeon servers.

---

## 🚀 Quick Start Example (Release V4)

```bash
# Activate virtual environment
source venv/bin/activate

# Execute long-context inference on Qwen2.5-32B with streaming prefill and NUMA interleave
numactl --interleave=all python code/scripts/inference_ris_v4.py \
  --model_class qwen2.5-32b \
  --window 87040 \
  --density 0.02 \
  --n_seeds 70 \
  --bypass_gen_map \
  --context_files data/genppi.txt,data/aom.txt,data/ajinshanensis.txt,data/meta.txt \
  --prompt_file code/scripts/benchmark/sample_qa_open_ended.json \
  --output_file results/output_responses.txt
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
