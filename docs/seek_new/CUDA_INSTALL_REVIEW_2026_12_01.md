# CUDA dependency review and proposed isolated installation — 1 December 2026

The uploaded `cuda-install-review.private.zip` has raw SHA-256 `5fcde87644d6fdf468fed4fa3bc26ce081342c741570d7151debfd8d286dffb3` and four expected members. Local inspection reconstructed the lock exactly, joined all 41 artifact names/versions/URLs/hashes to the resolver report, and verified all 57 applicable dependency requirements under its Python 3.11 Linux environment. Reported staged bytes total 3,101,467,341. Wheel payloads are not included in this ZIP and were not independently hashed locally.

Bindings:

- Lock: `d73ec067718e6ae98a23ec3f985b08373180de1e125d6245cd707302de2193c4`
- Resolution: `7186a071a94b3d449df3b154ec5ed7e99a1d524f1ce3667b3a7a25e74d23cce2`
- Raw staging receipt: `0f02363953f5a52df70086bc4c4976b2d9d066f7d3296873aff8a946c14dc5ca`

Core versions remain Torch 2.6.0+cu124, Transformers 4.44.2, Accelerate 1.12.0, Tokenizers 0.19.1 and SentencePiece 0.2.1. CUDA dependencies include NCCL 2.21.5, cuDNN 9.1.0.70 and Triton 3.2.0. Transitive versions differ from the earlier CPU environment, including packaging, PyYAML, regex, filelock, certifi and charset-normalizer. This is a separately locked environment, not a claim of identical dependencies or proven compatibility.

`install_isolated_cuda_environment.py` is prepared for explicit approval. Before creating anything, it verifies the reviewed files and all 41 actual wheel hashes/sizes on Jupyter. It refuses an existing prefix, including a dangling symlink. It creates a fresh venv at `/dataset/suaq0001/seek-envs/csham-lq-v2-cu124-v1`, installs offline with hash enforcement and no dependency resolution, then runs pip check, package-version checks and isolated import/API checks. The base Python runtime is reused; system site packages are disabled. Existing environments remain untouched.

No CUDA availability/device probing, process group, model, optimizer or job is executed. No downloads occur during installation. GPU driver/NCCL execution and memory fit remain unverified. Failure preserves the partial prefix and logs rather than deleting or silently retrying.

Four local CPU negative tests passed (missing approval, existing prefix, dangling symlink and changed lock). The installer itself was not run. CUDA wheel staging was authorized earlier; this new isolated-installation scope still requires approval. Approval would not grant GPU execution, production-interface installation or training.
