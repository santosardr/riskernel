# Author response to the independent reading of RIS-Kernel

*26 December 2026. The independent reading (https://cc.laoqi.cc/files/RIS-Kernel-2607.21927/v1/r1/slides.en.pdf, 1 October 2026) analyzed arXiv v1 (24 July 2026). The current version is v3 (4 December 2026), revised after peer review. This response separates what v3 already addressed from what remains open.*

---

Thank you for the careful reading. It was based on v1 (24 July 2026); the paper has since gone through peer review and been substantially revised. The current version is v3 (4 December 2026). Point by point:

**1. Per-view density vs. union density — addressed.**
v3 states the union coverage explicitly, U = 1-(1-d)^N, including that 1% density with 70 seeds covers about 50.5% of possible connections. A matched-budget ablation was added: a single static mask at density 0.50 falls to 53.12%, separating multi-seed topological diversity from raw connection volume.

**2. O(N log N) vs. the tested implementation — addressed, with the distinction made explicit.**
Section 3.6 of v3 separates the foundational asymptotic result (logarithmic degree/edge budgets) from the empirical fixed-density regime, where retained connections scale as ρN² — formally O(N²) with a large constant-factor reduction. v3 also states that the Python/PyTorch prototype materializes an N×N boolean mask and does not skip masked FLOPs in prefill; current savings are mainly in decoding via indexed KV slicing, and compiled sparse kernels (CSR/block-sparse, C++/Triton/llama.cpp) are future work.

**3. Structural-mode inconsistency — corrected.**
Abstract, text, Figure 1 and Table 5 now agree: Structural 1% with 10 seeds = 65.62% (50.0% gap recovery); with 30 seeds = 68.75% (75.0% gap recovery). Two residual editorial slips remain and will be fixed: the Figure 2 caption still says 75% for 10 seeds, and two passages still call 62.50% the 64k retrieval ceiling although Structural reaches 65.62%.

**4. Benchmark size and statistics — acknowledged as a limitation.**
v3 presents the work as an exploratory proof of concept, reports the paired tests with their limits (p = 0.227 at 32k; p = 0.078 at 64k), and names broader validation (LongBench, BAMBOO, Needle in a Haystack) as the essential next step. Best-configuration selection and multiplicity remain open caveats.

**5. Sub-1% retention — the criticism stands.**
The "over 90%" retention figure is based on absolute accuracy; by net gain over the no-context floor it is about 55.6%. The wording will be corrected.

**Still open, as the reading noted:** an isolated PFUS ablation; a complete end-to-end cost curve (union density, mask construction, prefill, decode, peak memory, latency vs. sequence length); and a larger benchmark. These are the priorities for the next version.

— Anderson R. Santos, FACOM/UFU
