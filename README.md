# codd-modulation

Noise-conditional latent-space modulation, factorization-error analysis, and vectorized PyTorch leaf-logit composition for Coupled Discrete Diffusion Language Models (anchored to [CoDD](https://github.com/liuanji/CoDD) and [PyJuice](https://github.com/Tractables/pyjuice)).

## Scope
- **Exact Probabilistic Circuit Verification:** Toy HMM/HCLT exact marginal and conditional inference verified against brute-force enumeration via `pytest`.
- **Vectorized `apply_pc_logits`:** Drop-in vectorized PyTorch replacement for the nested Python loop in `CoDD`'s `codd/model_class.py`, with numerical-equivalence tests and latency benchmarks.
- **Noise-Conditional Latent Modulation (Appendix E.1):** Continuous mask-ratio-conditioned latent mixture modulation vs. static binary `pc_frac` activation, with KL factorization-error analysis.

## Quickstart
```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check .
```
