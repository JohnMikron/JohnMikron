### JohnMikron

CUDA inference kernels, Windows/WDDM GPU runtimes, LLM systems profiling, and free-threaded concurrency in Python.

`CUDA C++ (PTX / SASS)` · `Windows WDDM / VMM` · `Quantized & MoE Inference` · `Python 3.13+ No-GIL` · `Rust / WASM` · [Engineering Notes](https://johnmikron.github.io)

| Area | Project | Verified Impact |
| :--- | :--- | :--- |
| **CUDA Kernels & Runtime** | [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) | **[22 merged PRs](https://github.com/iamwavecut/ninfer-all/pulls?q=is%3Apr+author%3AJohnMikron+is%3Amerged)** — quantized FlashAttention prefill & 2-CTA/SM decode (`1.29×` / `1.39×`, `#1511`/`#1514`), Gated DeltaNet (`1.40×`, `#1561`), `Q5_K` (`348 → 186 µs` RTX 3090, `#1227`/`#1447`), `Q6_K` (`4–9%` on 5 GPUs, `#1275`), `Q4_0`/`Q5_0` (`+44%` RTX 3090, `#1245`) |
| **Inference Engine & WDDM** | [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) | **[7 shipped](https://github.com/simplexai-labs/PolyStrata/pulls?q=is%3Apr+author%3AJohnMikron+is%3Amerged)** (`poly.14`–`poly.17`) — Blackwell `sm_120a` `ptxas` fix (`#695`), `--max-vram-mib` (`#794`), BasinKV/drafter VRAM (`#838`), `--min-answer-tokens` (`#876`) |
| **Custom Architecture CUDA** | [OVHai-LLM/llama.cpp#8](https://github.com/OVHai-LLM/llama.cpp/pull/8) & [Opinel-N8-GGUF](https://huggingface.co/JohnMikron/Olala-v1.0-mini-7A1B-Opinel-N8-GGUF) | **~12× decode speedup** (`12.95 → 154.78 t/s` RTX 3060; `186 t/s` H100) + **1,750+ downloads** on NaN-safe BF16-reconstructed GGUFs |
| **Upstream Runtime Fix** | [ggml-org/llama.cpp#33920](https://github.com/ggml-org/llama.cpp/pull/33920) | Bounded retry for transient Windows WDDM/WSL2 `CUDA_ERROR_NOT_READY` in VMM `cuMemSetAccess` (`Fixes #33681`) |
| **Systems & KV Forensics** | [XHToken/Spark-X2.6](https://github.com/XHToken/Spark-X2.6) & [spark-x-4b-systems-eval](https://github.com/JohnMikron/spark-x-4b-systems-eval) | 131K KV-cache forensics, 3-seed convergence & DSpark (`2.46×` / `145.95 t/s` RTX 3060) — integrated into official Wiki |

---

**CUDA & Local Inference Engines**
- **[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)** — **[22 merged PRs](https://github.com/iamwavecut/ninfer-all/pulls?q=is%3Apr+author%3AJohnMikron+is%3Amerged)**:
  - **Attention & Gated DeltaNet (`sm_80` → `sm_120a`):** 8-warp `Br=64 Bc=64` quantized FlashAttention prompt engine for `FP8`/`K8V4`/`NVFP4` (`26.79M → 0..2K` `LDS` bank conflicts, up to `1.29×` faster, [`#1511`](https://github.com/iamwavecut/ninfer-all/pull/1511)), compact `2-CTA/SM` `FP8`/`K8V4` split-KV decode (`1.25×–1.39×` faster at `16K` context, `0 ULP`, [`#1514`](https://github.com/iamwavecut/ninfer-all/pull/1514)), and 3-stage Gated DeltaNet chunked prefill swizzles, 4-warp `WY`/`WU` & `cp.async` `U`/`g` staging (up to `1.40×` end-to-end / `2.21×` `prepare_wy_wu`, [`#1561`](https://github.com/iamwavecut/ninfer-all/pull/1561)).
  - **Quantized GEMV & MMQ (`sm_75` → `sm_120a`):** Bank-conflict-free MMQ tile stores & async activation staging across `Q6_K` (`4–9%` faster across 5 GPUs incl. Quadro RTX 6000 in `2026-12-24.6`, [`#1275`](https://github.com/iamwavecut/ninfer-all/pull/1275)), `Q2_K`/`Q3_K` (`-8.19 KiB` SMEM/block, [`#1460`](https://github.com/iamwavecut/ninfer-all/pull/1460)), and `IQ1`/`IQ2` (`-99.96%..-100%` `STS` conflicts, [`#1495`](https://github.com/iamwavecut/ninfer-all/pull/1495)); cooperative `Q5_K` vector loads & Fused SwiGLU (`348 → 186 µs` on RTX 3090, enabled for 3060/3090/4090, [`#1227`](https://github.com/iamwavecut/ninfer-all/pull/1227), [`#1447`](https://github.com/iamwavecut/ninfer-all/pull/1447)); single-warp `Q4_0`/`Q5_0`/`Q4_1`/`Q5_1`/`Q8_0` schedules below `sm_90` (up to `+44%` on RTX 3090, [`#1245`](https://github.com/iamwavecut/ninfer-all/pull/1245), [`#1446`](https://github.com/iamwavecut/ninfer-all/pull/1446), [`#1187`](https://github.com/iamwavecut/ninfer-all/pull/1187)); `PTQ1_0` `cp.async` staging & I2F-free MMQ prefill ([`#1067`](https://github.com/iamwavecut/ninfer-all/pull/1067), [`#1079`](https://github.com/iamwavecut/ninfer-all/pull/1079)); and 3 MiB L2 cache reuse tiling ([`#935`](https://github.com/iamwavecut/ninfer-all/pull/935)).
  - **Correctness, profiling & Windows/WDDM:** `qsa_indexer` zero-edge boundary fix ([`#1025`](https://github.com/iamwavecut/ninfer-all/pull/1025)), WDDM hybrid-expert deadlock root-cause ([`#799`](https://github.com/iamwavecut/ninfer-all/issues/799) → [`#804`](https://github.com/iamwavecut/ninfer-all/pull/804)), reproducible RTX 3060 profiles, and native Windows/CUDA build & test fixes.
- **[simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)** — **[7 shipped (`poly.14`–`poly.17`)](https://github.com/simplexai-labs/PolyStrata/pulls?q=is%3Apr+author%3AJohnMikron+is%3Amerged)**:
  - Fixed CUDA 12 `sm_120a` `ptxas` `ACCESS_VIOLATION` via 2-step PTX unpack ([`#695`](https://github.com/simplexai-labs/PolyStrata/pull/695)), implemented `--max-vram-mib` WDDM budget cap ([`#794`](https://github.com/simplexai-labs/PolyStrata/pull/794)), BasinKV/drafter VRAM ledger accounting ([`#838`](https://github.com/simplexai-labs/PolyStrata/pull/838)), `--min-answer-tokens` overflow headroom ([`#876`](https://github.com/simplexai-labs/PolyStrata/pull/876)), and Windows 11 + RTX 3060 + non-AVX2 benchmarks.
- **[OVHai-LLM/llama.cpp#8](https://github.com/OVHai-LLM/llama.cpp/pull/8)**: Fused F32 MMVQ, GPU-grouped MoE (`GGML_OP_OLALA_MOE`), and T=1 Mamba-3 MIMO decode (with cache fusion) / Geodesic CUDA kernels for `Olala-v1.0-mini-7A1B` (`12.95 → 154.78 t/s` on RTX 3060 12GB; `73 → 186 t/s` on H100; `16,943/16,943` `test-backend-ops` passing).
- **[ggml-org/llama.cpp#33920](https://github.com/ggml-org/llama.cpp/pull/33920)**: Bounded retry for transient Windows WDDM/WSL2 `CUDA_ERROR_NOT_READY` in VMM `cuMemSetAccess` (`Fixes #33681`, HIP/MUSA guarded).
- **[JohnMikron/Olala-v1.0-mini-7A1B-Opinel-N8-GGUF](https://huggingface.co/JohnMikron/Olala-v1.0-mini-7A1B-Opinel-N8-GGUF)** & **[Prebuilt CUDA 12.8 Releases](https://github.com/JohnMikron/llama.cpp/releases)**: Streaming W8A16 → BF16 reconstruction & NaN-safe GGUFs (`Q3_K_M`–`Q8_0`, `~149 t/s` decode / `1,069 t/s` prefill on RTX 3060; **1,750+ downloads**).

**LLM Systems & KV-Cache Forensics**
- **[JohnMikron/spark-x-4b-systems-eval](https://github.com/JohnMikron/spark-x-4b-systems-eval)** & **[XHToken/Spark-X2.6](https://github.com/XHToken/Spark-X2.6)** ([`#33`](https://github.com/XHToken/Spark-X2.6/discussions/33), [`#19`](https://github.com/XHToken/Spark-X2.6/issues/19), [`#20`](https://github.com/XHToken/Spark-X2.6/issues/20), [`#17`](https://github.com/XHToken/Spark-X2.6/issues/17)): 131K KV-cache compaction forensics, 3-seed thinking convergence (reflected in official Wiki), DSpark speculative decoding (`2.46×` / `145.95 t/s` on RTX 3060 + Windows MSVC build patch), and 12/12 BF16 Greek decoding regression traces.
- **[deepseek-ai/deepseek-harness#6649](https://github.com/deepseek-ai/deepseek-harness/discussions/6649)**: Diagnosed Windows NTFS nanosecond timestamp jitter and cross-drive path resolution bugs.

**Original Systems Projects**
- **[JohnMikron/Atomix](https://github.com/JohnMikron/Atomix)** ([PyPI: `atomix-stm` v5.0.2](https://pypi.org/project/atomix-stm/)): Rust/PyO3 (`gil_used=false`) + pure-Python free-threading concurrency primitives (`ConcurrentDict`, `AtomicCounter`, Sharded LRU, `asyncio` bridge) and deadlock-free TL2/MVCC STM for Python 3.13t/3.14t.
- **[JohnMikron/zeroclaw-solana-payguard](https://github.com/JohnMikron/zeroclaw-solana-payguard)**: Rust/WASM prompt-injection-proof spend firewall, Token-2022 TLV parser, and Solana Pay POS terminal for ZeroClaw.

**Hugging Face Benchmarks**
- [Olala-v1.0-mini-7A1B-GGUF (#5)](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/discussions/5) · [APEX-GGUF (#1)](https://huggingface.co/Myric/Olala-v1.0-mini-7A1B-APEX-GGUF/discussions/1) · [Opinel-N8 (#1)](https://huggingface.co/maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8/discussions/1) · [Spark-X2.6-4B (#58)](https://huggingface.co/XHToken/Spark-X2.6-4B/discussions/58)

**Contact**
- Email: `johnmikron [at] proton.me`
- Notes: [johnmikron.github.io](https://johnmikron.github.io)
- Available for select async collaborations & sponsored milestones (CUDA kernels, Windows/WDDM runtimes, local LLM inference).
- [GitHub Discussions](https://github.com/JohnMikron/JohnMikron/discussions) · [huggingface.co/JohnMikron](https://huggingface.co/JohnMikron)
