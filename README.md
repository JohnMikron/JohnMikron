### JohnMikron

Working on CUDA inference kernels, LLM runtime profiling, and concurrency in Python.

**CUDA & Local Inference Engines**
- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) ([`#777`](https://github.com/iamwavecut/ninfer-all/pull/777), [`#793`](https://github.com/iamwavecut/ninfer-all/pull/793), [`#795`](https://github.com/iamwavecut/ninfer-all/pull/795), [`#797`](https://github.com/iamwavecut/ninfer-all/pull/797), [`#807`](https://github.com/iamwavecut/ninfer-all/pull/807) merged; [`#799`](https://github.com/iamwavecut/ninfer-all/issues/799) → [`#804`](https://github.com/iamwavecut/ninfer-all/pull/804)): Native Windows/CUDA (`sm_86`) build, test, and kernel fixes (vcpkg `zlib` link/staging, Windows snapshot path separators, non-Blackwell TMA guard, Gemma-4 kernel test, and WDDM hybrid-expert deadlock root-cause + verification).
- [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) ([`#668`](https://github.com/simplexai-labs/PolyStrata/pull/668) in `v0.2.20-poly.14`; [`#695`](https://github.com/simplexai-labs/PolyStrata/pull/695), [`#694`](https://github.com/simplexai-labs/PolyStrata/pull/694)): Fixed `setup --calibrate` for Qwen4/non-calibratable packs, isolated and fixed CUDA 12 `sm_120a` `ptxas` `ACCESS_VIOLATION` (`qwen4_qsa_tc`), and published `v0.2.20-poly.14` Windows 11 + RTX 3060 + AVX1 (no-AVX2) benchmark.
- [OVHai-LLM/llama.cpp#8](https://github.com/OVHai-LLM/llama.cpp/pull/8): Fused F32 MMVQ, GPU-grouped MoE (`GGML_OP_OLALA_MOE`), and T=1 Mamba-3 MIMO decode (with cache fusion) / Geodesic CUDA kernels for `Olala-v1.0-mini-7A1B`.
  - `tg128` went from `12.95` to `154.78 t/s` (~12x) on RTX 3060 12GB (`sm_86`, Q5_K_M; `986/986` `test-backend-ops` passing after Dec 1 sync) and `73` to `186 t/s` on NVIDIA H100 (`sm_90`, `16,943/16,943` `test-backend-ops` passing).
- [ggml-org/llama.cpp#33920](https://github.com/ggml-org/llama.cpp/pull/33920): Bounded retry for transient Windows WDDM/WSL2 `CUDA_ERROR_NOT_READY` in VMM `cuMemSetAccess` (`Fixes #33681`, HIP/MUSA guarded).
- [JohnMikron/llama.cpp Releases](https://github.com/JohnMikron/llama.cpp/releases): Prebuilt Windows x64 CUDA 12.8 binaries (`sm_86` / `sm_89`).
- [JohnMikron/Olala-v1.0-mini-7A1B-Opinel-N8-GGUF](https://huggingface.co/JohnMikron/Olala-v1.0-mini-7A1B-Opinel-N8-GGUF): Reconstructed W8A16 → BF16 & NaN-safe GGUFs (`Q3_K_M`–`Q8_0`) of `maurienne-ai`'s loop-free Opinel N°8 (`~149 t/s` decode, `1,069 t/s` prefill on RTX 3060; 1,000+ downloads).

**LLM Systems & KV-Cache Forensics**
- [JohnMikron/spark-x-4b-systems-eval](https://github.com/JohnMikron/spark-x-4b-systems-eval): Agentic systems evaluation, C11/Rust/Python prototypes, and KV-cache telemetry for Spark-X2.6 (4B & 1.7B).
- [XHToken/Spark-X2.6#33](https://github.com/XHToken/Spark-X2.6/discussions/33), [#19](https://github.com/XHToken/Spark-X2.6/issues/19), [#20](https://github.com/XHToken/Spark-X2.6/issues/20), [#17](https://github.com/XHToken/Spark-X2.6/issues/17): 131K KV-cache compaction forensics, 3-seed thinking convergence (reflected in official Wiki), DSpark speculative decoding (`2.46×` decode / `145.95 tok/s` on RTX 3060 + Windows MSVC build patch), and cross-version Greek decoding regression.

**Python 3.13+ Free-Threading (No-GIL)**
- [JohnMikron/Atomix](https://github.com/JohnMikron/Atomix) ([PyPI: `atomix-stm` v4.4.0](https://pypi.org/project/atomix-stm/)): Pure-Python Software Transactional Memory (STM) with MVCC snapshot isolation, adaptive history reaping, and persistent HAMT structures.

**Agent Security / Rust WASM**
- [JohnMikron/zeroclaw-solana-payguard](https://github.com/JohnMikron/zeroclaw-solana-payguard): Solana Pay POS terminal, Token-2022 TLV parsing, net-delta spend firewall, and prompt-injection-proof WASM plugin for ZeroClaw.

**Runtime Debugging**
- [deepseek-ai/deepseek-harness#6649](https://github.com/deepseek-ai/deepseek-harness/discussions/6649): Diagnosed NTFS nanosecond timestamp jitter and cross-drive path resolution issues on Windows.

**Hugging Face Benchmarks**
- [Olala-v1.0-mini-7A1B-GGUF (#5)](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/discussions/5)
- [Olala-v1.0-mini-7A1B-APEX-GGUF (#1)](https://huggingface.co/Myric/Olala-v1.0-mini-7A1B-APEX-GGUF/discussions/1)
- [Olala-v1.0-mini-7A1B-Opinel-N8 (#1)](https://huggingface.co/maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8/discussions/1)
- [Spark-X2.6-4B (#58)](https://huggingface.co/XHToken/Spark-X2.6-4B/discussions/58)

**Contact**
- Email: `johnmikron [at] proton.me`
- [GitHub Discussions](https://github.com/JohnMikron/JohnMikron/discussions)
- [huggingface.co/JohnMikron](https://huggingface.co/JohnMikron)
