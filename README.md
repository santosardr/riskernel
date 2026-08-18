# RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20476759.svg)](https://doi.org/10.5281/zenodo.20476759)
[![Code Ocean](https://img.shields.io/badge/Code%20Ocean-Capsule-blue)](https://doi.org/10.24433/CO.0351350.v1)

> [!NOTE]
> **RIS-Kernel** is the concrete systems-level implementation and continuation of the original **RIS (Reduced Interaction Sampling)** framework. While the theoretical foundations, mathematical proofs, and initial simulations are established in the [RIS Repository](https://github.com/santosardr/ris) (theory), this repository delivers the practical implementation, kernel execution patterns, and production-scale CPU-bound inference engine (practice).

This repository contains the official implementation of **RIS-Kernel**, a systems-level sparse attention inference engine that runs massive context windows (64k+ tokens) on commodity, unaccelerated CPU hardware.

---

## 📖 Abstract

> Full self-attention in large language models scales as $O(N^2)$, limiting long-context document analysis to 65,536 tokens and requiring costly GPU clusters. The Reduced Interaction Sampling (RIS) inference engine addresses this constraint as a model-agnostic architecture. Without modifying weights, RIS reduces self-attention complexity to $O(N \log N)$ using sparse stochastic geometry that fits within commodity memory limits. We validate RIS on Qwen2-1.5B-Instruct across two regimes. In controlled evaluations at 32,768 tokens (where native dense attention serves as the upper bound), RIS-Stochastic at 1% density and 70 ensemble seeds achieves 75.00% accuracy, outperforming the native dense baseline (71.88%), while RIS-Stochastic at 5% density and 10 seeds matches it (71.88%). This demonstrates that sparse attention acts as a regularizer: low density (1%) over multiple seeds filters out sequence-level noise, whereas higher density (5%) reintroduces distractor noise. Under the tightest budget, RIS-Structural reaches 68.75% accuracy at 1% density with just 10 seeds, recovering 75% of the contextual gap relative to the zero-context floor (59.38%). At 65,536 tokens, where dense attention triggers out-of-memory faults, RIS yields retrieval gains of up to 14.06 percentage points over the zero-context floor (51.56%). All evaluations run on commodity, unaccelerated CPU servers (16–128 GB of RAM), demonstrating that long-context LLM inference is feasible on standard academic hardware without GPU acceleration.

---

## 🔬 Scientific Context & PoC

RIS-Kernel acts as a model-agnostic layer that intercepts attention calls at runtime. By implementing Reduced Interaction Sampling (RIS), it bypasses the $O(N^2)$ memory and compute bottleneck of standard Transformers.

We utilize **Qwen2-1.5B** as a Proof of Concept (PoC). Demonstrating that RIS can stabilize and guide retrieval in a compact model proves that the architecture maintains contextual coherence even under severe parameter constraints, scaling naturally to larger architectures.

---

## ⚠️ Hardware Disclaimer & Performance

This implementation is optimized for **CPU-only execution** to enable long-context experiments on commodity academic machines (like standard workstations or departmental servers).

- **RAM Requirements**: ~100GB+ RAM is required for stable 65,536 token inference sessions.
- **CPU Performance**: 
    - **Prefill**: ~50 minutes for 65k tokens (one-time cost, cached thereafter).
    - **Generation**: ~5 seconds per token.
- **GPU Note**: CUDA support is experimental. Running on GPU will drastically reduce prefill/generation times but requires high VRAM.

---

## 🛠️ Components

- [scripts/ris_attention_v4.py](file:///home/anderson/repos/myarticles/ris/riskernel/scripts/ris_attention_v4.py): Enhanced RIS sparse attention kernel supporting Qwen2.5 (1.5B–32B) with dynamic boundary safeguards (v4).
- [scripts/inference_ris_v4.py](file:///home/anderson/repos/myarticles/ris/riskernel/scripts/inference_ris_v4.py): Production inference engine with dual-hash caching, native chat, and batch QA evaluation mode (v4).
- [scripts/ris_attention.py](file:///home/anderson/repos/myarticles/ris/riskernel/scripts/ris_attention.py): Core implementation of the Reduced Interaction Sampling sparse geometry (v3 legacy).
- [scripts/inference_ris_v3.py](file:///home/anderson/repos/myarticles/ris/riskernel/scripts/inference_ris_v3.py): Legacy CPU-bound inference engine for 7B/14B models (v3 legacy).
- [download_model.py](file:///home/anderson/repos/myarticles/ris/riskernel/download_model.py): Model downloader for Qwen2, Qwen2.5, and TinyLlama checkpoints.
- [extract_pdf.py](file:///home/anderson/repos/myarticles/ris/riskernel/extract_pdf.py): Text optimizer tailored for academic PDFs (strips hyphens, reconstructs paragraphs).

---

## 🚀 Getting Started

### 1. Installation (CPU-only)
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
```

### 2. Download Models
Run the downloader script to fetch Qwen2-1.5B or Qwen2.5 checkpoints:
```bash
python download_model.py
# Select Qwen2 1.5B or Qwen2.5 models
```

### 3. Prepare Context
Extract and reconstruct clean text from biochemical or biomedical PDFs (e.g. textbook chapters or articles):
```bash
python extract_pdf.py articles/your_paper.pdf data/processed_context.txt
```

### 4. Run Inference (v4 Engine)

#### Chat / Interactive Mode:
Launch the inference engine using `--dtype bfloat16` for optimal precision and memory efficiency:
```bash
python scripts/inference_ris_v4.py \
  --model_name Qwen/Qwen2-1.5B-Instruct \
  --window 32768 \
  --dtype bfloat16 \
  --density 0.01 \
  --n_seeds 70 \
  --context_files data/processed_context.txt
```

#### Batch QA Evaluation Mode (Discriminative or Open-Ended):
Evaluate multiple-choice or open-ended QA datasets in batch non-interactive mode:
```bash
python scripts/inference_ris_v4.py \
  --model_name Qwen/Qwen2-1.5B-Instruct \
  --window 32768 \
  --dtype bfloat16 \
  --density 0.01 \
  --n_seeds 70 \
  --temp 0.0 \
  --repetition_penalty 1.0 \
  --prompt_file scripts/benchmark/sample_qa_multiple_choice.json \
  --output_file results_mc.csv \
  --context_files data/genppi.txt,data/meta.txt,data/aom.txt,data/ajinshanensis.txt
```

#### Key Arguments:
- `--model_name` / `--model_class`: HuggingFace Model ID or alias (e.g., `Qwen/Qwen2-1.5B-Instruct`, `qwen2.5-32b`).
- `--window`: Context window size in tokens.
- `--dtype`: Precision selection (`bfloat16` recommended for RAM efficiency and numerical stability; `float32` available for Haswell CPUs).
- `--density`: Active attention density fraction (e.g., `0.01` for 1%, `0.05` for 5%).
- `--n_seeds`: Number of stochastically projected masks to ensemble.
- `--prompt_file`: Path to prompt text or batch QA JSON file.
- `--output_file`: Path to save evaluation outputs.
- `--save_graph`: Exports the attention topology to a `.dot` file.

---

## 📈 Empirical Validation & Benchmarks

In real-world CPU-only evaluation on an unaccelerated academic server (16 GB RAM, 0 GPUs), **Qwen2-1.5B-Instruct** running under **RIS-Kernel v4** (`--dtype bfloat16`, `--density 0.01`, `--n_seeds 70`, `--window 32768`) across full-length domain papers (`genppi.txt`, `meta.txt`, `aom.txt`, `ajinshanensis.txt`) demonstrated state-of-the-art accuracy and memory efficiency:

| Task / Evaluation Regime | Benchmark Set | Hardware Setup | Accuracy / Performance | Key Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Discriminative Multiple-Choice QA** | 10 Technical Articles Questions | CPU-Only (16 GB RAM) | **100.0% (10/10)** | Perfect discriminative classification across choices (A, B, C, D, E) with high confidence log-probabilities (up to 99.96%). |
| **Open-Ended Generative QA** | 10 Biochemical Technical Questions | CPU-Only (16 GB RAM) | **High Technical Fidelity** | Accurately extracted complex domain terms (*MCR complex*, *ANME-2*, *Tetragonisca angustula*, *Random Forest*, *WGP centrality*). |
| **Memory Footprint & KV-Cache** | 32,768 Tokens Context | CPU-Only (16 GB RAM) | **~28.8s Restoration** | Reused cached dual-hash state, skipping prefill on subsequent runs and executing within ~280 MB RAM footprint. |

---

## 📊 Visualization
You can export the sparse attention topology with the `--save_graph` flag. Open the resulting `.dot` file in Graphviz or Gephi to inspect the attention retrieval maps.

---

## 📄 License & Citation

The code is available for scientific transparency and reproducibility under the MIT License. If you use this work, please cite the preprint:

```bibtex
@misc{santos2026riskernel,
  author    = {Santos, Anderson R.},
  title     = {RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20476759},
  url       = {https://doi.org/10.5281/zenodo.20476759}
}
```
