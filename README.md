# RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention

[![Sci Rep](https://img.shields.io/badge/Sci%20Rep-10.1038%2Fs41598--026--59160--z-0077b5.svg)](https://doi.org/10.1038/s41598-026-59160-z)
[![arXiv](https://img.shields.io/badge/arXiv-2607.21927-b31b1b.svg)](https://arxiv.org/abs/2607.21927)
[![Code Ocean](https://img.shields.io/badge/Code%20Ocean-Capsule-blue)](https://doi.org/10.24433/CO.0351350.v1)

This repository contains the official implementation of **RIS-Kernel**, a systems-level sparse attention inference engine that runs massive context windows (64k+ tokens) on commodity, unaccelerated CPU hardware.

> [!IMPORTANT]
> **Update Notice (Dec 2026):** If you cloned this repository earlier and are experiencing hallucinations or `cache_position` errors with newer `transformers` (`>= 5.0`), please run `git pull` and reinstall the dependencies (`pip install -r code/scripts/requirements-cpu.txt` or `requirements-gpu.txt`, which now pin `transformers==4.46.3` alongside runtime compatibility for `transformers >= 5.0`).

---

## 📖 Abstract

> Full self-attention in large language models scales as $O(N^2)$, limiting long-context document analysis to 65,536 tokens and requiring costly GPU clusters. The Reduced Interaction Sampling (RIS) inference engine addresses this constraint as a model-agnostic architecture. Without modifying weights, RIS introduces sparse stochastic attention geometries that operate under extreme connection pruning (pruning up to 99% of pairwise interactions under 1% density) while preserving factual retrieval. While foundational graph-theoretic RIS formulations establish an asymptotic $O(N \log N)$ interaction bound under logarithmic edge budgets, this implementation evaluates a practical fixed-density sampling regime on unaccelerated commodity CPU systems. We validate RIS on Qwen2-1.5B-Instruct across two regimes. In controlled evaluations at 32,768 tokens (where native dense attention serves as the upper bound), RIS-Stochastic at 1% density and 70 ensemble seeds achieves 75.00% accuracy, outperforming the native dense baseline (71.88%), while RIS-Stochastic at 5% density and 10 seeds matches it (71.88%). This exploratory finding suggests that stochastic attention sparsification can act as an attention regularizer, where multi-seed sampling filters sequence-level distractors without discarding factual anchors. Under a constrained budget, RIS-Structural reaches 65.62% accuracy at 1% effective density with 10 seeds (recovering 50.0% of the contextual gap relative to the 59.38% zero-context floor) and reaches 68.75% (75.0% gap recovery) with 30 seeds, matching the performance attained by 2% density at 10 seeds. At 65,536 tokens, where dense attention triggers out-of-memory faults, RIS yields retrieval gains of up to 14.06 percentage points over the zero-context floor (51.56%). All evaluations run on commodity, unaccelerated CPU servers (16–128 GB of RAM), demonstrating that long-context LLM inference is feasible on standard academic hardware without GPU acceleration.

---

## 🔬 Scientific Context & Systems Architecture

RIS-Kernel acts as a model-agnostic layer that intercepts attention calls at runtime. By implementing Reduced Interaction Sampling (RIS), it bypasses the $O(N^2)$ memory and compute bottleneck of standard Transformers.

### Architectural Blueprint (Prefill vs. Autoregressive Decoding)
1. **High-Level Reference Prototype**: In pure Python/PyTorch, the prefill mask is materialized as a lightweight boolean tensor to interface with native `F.scaled_dot_product_attention`, maintaining 100% plug-and-play compatibility across Hugging Face architectures without custom compilation.
2. **Autoregressive Decoding Acceleration ($q=1$)**: The primary runtime compute and memory savings are achieved during token generation. The **Hybrid Anchor** and **Pre-Fusion Unified Softmax (PFUS)** perform indexed slicing on the accumulated Key/Value cache via `torch.index_select`, evaluating attention strictly over the unique union of sampled tokens ($\rho_{\text{union}} N \ll N$) and completely bypassing dense attention over discarded history.
3. **Low-Level Native Roadmap**: Future production implementations target compiled C++, Triton, and `llama.cpp` integration, where Compressed Sparse Row (CSR) or block-sparse representations eliminate 2D mask tensors and deliver subquadratic memory scaling across both prefill and decoding phases.

---

## 📰 News, Articles & Media Highlights

Explore technical analyses, benchmark comparisons, and reflections on RIS-Kernel:

- 💬 **[Dec 2026] Author Response to the Independent Reading of RIS-Kernel**
  *Point-by-point reply to the independent critical reading of v1, against the current v3.*
  👉 **[Read Article](news/author-response-independent-reading.md)**

* 🏎️ **[Aug 2026] The Long-Context Inference Grand Prix: Why RIS-Kernel Outpaces Current LLM Optimizations**  
  *A 4-way technical comparison (RIS-Kernel vs. FlashAttention, KV Quantization & Linear Attention).*  
  👉 **[Read Article](news/2026-08-22-llm-race-analysis.md)**

* 🤖 **[Aug 2026] Evolution to 32B Models: Scaling Long-Context Inference on Disk**  
  *5-step evolution scaling RIS-Kernel to 32B parameter models on consumer disk hardware.*  
  👉 **[Read Article](news/2026-08-15-scaling-32b-on-disk.md)**

* 💭 **[Aug 2026] "That's the Question": Reflections on Innovation Diffusion in Science**  
  *An essay on Everett Rogers' Diffusion of Innovations and Mark Granovetter's Threshold Model.*  
  👉 **[Read Essay](news/2026-08-10-reflection-on-innovation-diffusion.md)**

* 🤗 **[Jul 2026] Hugging Face Daily Papers Highlight**  
  *Featured in the Hugging Face Daily Papers index.*  
  👉 **[View on Hugging Face](https://huggingface.co/papers/2607.21927)** | **[View on alphaXiv](https://www.alphaxiv.org/abs/2607.21927)**

* 📂 **[View All Articles & Media Index](news/README.md)**

---

## ⚡ Hardware Requirements & Performance Guidance

This implementation is optimized for **CPU-only execution** on commodity academic hardware (standard workstations or departmental servers) while remaining fully compatible with **GPU environments (CUDA / PyTorch GPU)**:

- **GPU Acceleration**: RIS-Kernel drops peak VRAM at 40,000 tokens from **36.2 GB down to ~9.4 GB** (-75% reduction), allowing 40k+ context windows to run on single free cloud GPUs (e.g., NVIDIA T4 15 GB on Google Colab or Kaggle) with generation speeds of **multiple tokens per second**.
- **CPU Execution**:
  - **RAM Requirements**: ~16–32 GB RAM for 1.5B models; ~64–128 GB RAM for 32B models.
  - **NUMA Acceleration**: On multi-socket Xeon servers, prefix commands with `numactl --interleave=all`.
  - **CPU Multi-Threading**: Set `--threads 8` to avoid bus contention on multi-core servers.

---

## 🛠️ Components

- [scripts/ris_attention_v4.py](file:///home/anderson/repos/riskernel/scripts/ris_attention_v4.py): Enhanced RIS sparse attention kernel supporting Qwen2.5 (1.5B–32B) with dynamic boundary safeguards (v4).
- [scripts/inference_ris_v4.py](file:///home/anderson/repos/riskernel/scripts/inference_ris_v4.py): Production inference engine with multi-scale model support (1.5B to 32B), streaming prefill, schema-aware batch QA, and GPU/CPU auto-dispatch.
- [scripts/ris_attention.py](file:///home/anderson/repos/riskernel/scripts/ris_attention.py): Core implementation of Reduced Interaction Sampling sparse attention geometry (v3 legacy).
- [scripts/inference_ris_v3.py](file:///home/anderson/repos/riskernel/scripts/inference_ris_v3.py): Legacy CPU-bound inference engine for 7B/14B models (v3 legacy).
- [download_model.py](file:///home/anderson/repos/riskernel/download_model.py): Model downloader for Qwen2, Qwen2.5, and TinyLlama checkpoints.
- [extract_pdf.py](file:///home/anderson/repos/riskernel/extract_pdf.py): Text optimizer tailored for academic PDFs (strips hyphens, reconstructs paragraphs).
- [scripts/benchmark/sample_qa_open_ended.json](file:///home/anderson/repos/riskernel/scripts/benchmark/sample_qa_open_ended.json): Reference dataset with 10 open-ended scientific questions.
- [scripts/benchmark/sample_qa_multiple_choice.json](file:///home/anderson/repos/riskernel/scripts/benchmark/sample_qa_multiple_choice.json): Reference dataset with 10 multiple-choice questions (balanced A–E options).

---

## 🚀 Getting Started

### 🌐 1. Try Live Without Installing (Hugging Face, Colab & Kaggle)

If you want to experiment with RIS-Kernel immediately without setting up a local environment or installing any software, try these zero-install options:

1. **🤗 Hugging Face Space Live Web Demo**:
   Try the interactive web interface directly in your browser:
   👉 **[Hugging Face Space Demo](https://huggingface.co/spaces/santosardr/ris-kernel-demo)**

2. **⚡ Free Cloud Notebooks with 15 GB GPUs (Google Colab & Kaggle)**:
   Run RIS-Kernel on free cloud T4 GPUs (15 GB VRAM) with zero installation required:
   - **Google Colab (Instant Benchmark)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1P83WXQ5YztDsH9mQnIumGtAQ3udLwpTs?usp=sharing)
   - **Google Colab (Upload Your Own PDFs)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11KmX2KyZXoxlISUpKVkxFfSETVz3NsSO?usp=sharing)
   - **Kaggle Notebooks (Dual GPU / 30GB CPU RAM)**: [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/santosardr/ris-kernel-upload-your-self-kaggle-ipynb)

---

### 💻 2. Local Installation (CPU-only)
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
```

*(Note: For GPU execution, install standard CUDA PyTorch: `pip install torch torchvision torchaudio`)*

### 3. Download Models
Run the downloader script to fetch model weights:
```bash
python download_model.py
# Select Qwen2 1.5B or Qwen2.5 32B
```

### 4. Prepare Context
Extract and reconstruct clean text from biochemical or biomedical PDFs (e.g. textbook chapters or articles):
```bash
python extract_pdf.py articles/your_paper.pdf data/processed_context.txt
```

### 5. Run Inference

#### A. Non-Interactive Prompt Mode (Single Query or File)
To run a single query against long documents non-interactively and exit immediately:

```bash
PYTHONPATH=code/scripts python code/scripts/inference_ris_v4.py \
  --model_class qwen2 \
  --window 31744 \
  --chat_buffer 1024 \
  --context_files code/scripts/data/genppi.txt \
  --prompt "What is the role of Random Forest in GenPPi?"
```

You can also read the prompt query directly from a text file:
```bash
PYTHONPATH=code/scripts python code/scripts/inference_ris_v4.py \
  --model_class qwen2 \
  --window 31744 \
  --chat_buffer 1024 \
  --context_files code/scripts/data/genppi.txt \
  --prompt_file data/prompt.txt
```

#### B. Interactive Chat Mode
To start a multi-turn chat session inside your terminal, ensure that the total capacity (`window` + `chat_buffer`) does not exceed the model's native ceiling (e.g., 32,768 tokens for Qwen2 1.5B):

**Option 1 (Custom chat buffer, maximizing document window):**
```bash
PYTHONPATH=code/scripts python code/scripts/inference_ris_v4.py \
  --model_class qwen2 \
  --window 30000 \
  --chat_buffer 2768 \
  --context_files code/scripts/data/genppi.txt
```

**Option 2 (Default chat buffer of 8192, reducing window to compensate):**
```bash
PYTHONPATH=code/scripts python code/scripts/inference_ris_v4.py \
  --model_class qwen2 \
  --window 24576 \
  --context_files code/scripts/data/genppi.txt
```

#### C. Standard Long-Context Execution
Launch the inference engine on single context documents using `--dtype bfloat16` for optimal precision and memory efficiency:
```bash
python code/scripts/inference_ris_v4.py \
  --model_name Qwen/Qwen2-1.5B-Instruct \
  --window 32768 \
  --dtype bfloat16 \
  --density 0.01 \
  --n_seeds 70 \
  --context_files code/scripts/data/genppi.txt
```

#### Key Arguments:
- `--window`: Context window size in tokens.
- `--density`: Active attention density fraction (e.g., `0.01` for 1%, `0.05` for 5%).
- `--n_seeds`: Number of stochastically projected masks to ensemble.
- `--save_graph`: Exports the attention topology to a `.dot` file.
- `--model_class` / `--model_name`: Model family, alias, or HuggingFace ID (`Qwen/Qwen2-1.5B-Instruct`, `qwen2.5-32b`, `tinyllama`).
- `--dtype`: Precision selection (`bfloat16` recommended for optimal RAM efficiency and numerical stability; `float32` available for Haswell CPUs).
- `--prompt_file`: Path to a prompt file or batch QA JSON dataset.
- `--output_file`: Destination file for generated responses or CSV results.

---

### 🌟 Advanced Release V4 Execution Examples

#### Example A: Qwen2.5-32B Large Model Execution (NUMA Accelerated)
Run large-scale 32-billion parameter models over multi-document contexts with streaming chunked prefill:
```bash
numactl --interleave=all python code/scripts/inference_ris_v4.py \
  --model_class qwen2.5-32b \
  --window 87040 \
  --density 0.02 \
  --n_seeds 70 \
  --temp 0.0 \
  --repetition_penalty 1.0 \
  --context_files code/scripts/data/genppi.txt,code/scripts/data/aom.txt,code/scripts/data/ajinshanensis.txt,code/scripts/data/meta.txt \
  --prompt_file code/scripts/benchmark/sample_qa_open_ended.json \
  --output_file results/output_responses.txt
```

#### Example B: Qwen2 (1.5B) Fast Benchmark Sweep (Discriminative Multiple-Choice QA)
Run discriminative logit scoring across structured JSON datasets with isolated per-question KV-cache cropping using `--dtype bfloat16`:
```bash
python code/scripts/inference_ris_v4.py \
  --model_name Qwen/Qwen2-1.5B-Instruct \
  --window 32768 \
  --dtype bfloat16 \
  --density 0.01 \
  --n_seeds 70 \
  --temp 0.0 \
  --repetition_penalty 1.0 \
  --context_files code/scripts/data/genppi.txt,code/scripts/data/meta.txt,code/scripts/data/aom.txt,code/scripts/data/ajinshanensis.txt \
  --prompt_file code/scripts/benchmark/sample_qa_multiple_choice.json \
  --output_file results/benchmark_results_mc.csv
```

---

## 📈 Empirical Validation & Benchmarks

In real-world CPU-only evaluation on an unaccelerated academic server (16 GB RAM, 0 GPUs), **Qwen2-1.5B-Instruct** running under **RIS-Kernel v4** (`--dtype bfloat16`, `--density 0.01`, `--n_seeds 70`, `--window 32768`) across 4 full-length academic papers (`genppi.txt`, `meta.txt`, `aom.txt`, `ajinshanensis.txt`) demonstrated state-of-the-art accuracy and memory efficiency:

| Task / Evaluation Regime | Benchmark Set | Hardware Setup | Accuracy / Performance | Key Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Discriminative Multiple-Choice QA** | 10 Technical Articles Questions | CPU-Only (16 GB RAM) | **100.0% (10/10)** | Perfect discriminative classification across choices (A, B, C, D, E) with high confidence log-probabilities (up to 99.96%). |
| **Budget-Matched Ablation Study** | 32 Complex QA (32,768 Tokens Window) | CPU-Only (128 GB Server) | **75.00% vs. 53.12% (+21.88% Gain)** | Evaluated under identical pairwise connection budget ($\approx 50\%$ union). Distributed multi-seed ensemble ($S=70, \rho=1\%$) achieves **75.00%** (24/32), whereas a monolithic static single mask ($S=1, \rho=50\%$) collapses to **53.12%** (17/32), falling below zero-context baseline (59.38%). |
| **Open-Ended Generative QA** | 10 Biochemical Technical Questions | CPU-Only (16 GB RAM) | **High Technical Fidelity** | Accurately extracted complex domain terms (*MCR complex*, *ANME-2*, *Tetragonisca angustula*, *Random Forest*, *WGP centrality*). |
| **Memory Footprint & KV-Cache** | 32,768 Tokens Context | CPU-Only (16 GB RAM) | **~28.8s Restoration** | Reused cached dual-hash state, skipping prefill on subsequent runs and executing within ~280 MB RAM footprint. |

> **Reproducing the 50% Budget Ablation Experiment**:
> To reproduce the matched-budget ablation experiment ($S=1, \rho=50\%$ vs. $S=70, \rho=1\%$) evaluated in the manuscript:
> ```bash
> bash code/scripts/benchmark32/run_ablation_50pct.sh
> ```
> Results are logged automatically to `code/scripts/benchmark32/results_ablation_50pct_32k.csv`.


---

## 📊 Visualization
You can export the sparse attention topology with the `--save_graph` flag. Open the resulting `.dot` file in Graphviz or Gephi to inspect the attention retrieval maps.

---

## 📢 Release Notes & Changelog
See [RELEASE_NOTES_V4.md](RELEASE_NOTES_V4.md) for full details on Release V4 capabilities, multi-scale model scaling, streaming prefill metrics, and memory optimization benchmarks.

---

## 📄 License & Citation

The code is available for scientific transparency and reproducibility under the MIT License. If you use this work, please cite both the theoretical paper and the repository implementation:

```bibtex
@article{santos2026ris,
  author    = {Santos, Anderson R.},
  title     = {Towards million-token context windows: a topology-preserving framework for adaptive transformer sparsification},
  journal   = {Scientific Reports},
  year      = {2026},
  doi       = {10.1038/s41598-026-59160-z},
  url       = {https://doi.org/10.1038/s41598-026-59160-z}
}

@misc{santos2026riskernelmodelagnosticarchitecturelongcontext,
  title     = {RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention}, 
  author    = {Santos, Anderson R.},
  year      = {2026},
  eprint    = {2607.21927},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url       = {https://arxiv.org/abs/2607.21927}, 
}
```
