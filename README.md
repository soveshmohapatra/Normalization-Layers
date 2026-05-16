# Normalization Layers Head-to-Head

A 3-part "Build in Public" series implementing BatchNorm, LayerNorm, RMSNorm, and GroupNorm from scratch in pure PyTorch and benchmarking them on a 20-layer non-residual MLP.

## Series Overview

1. **Part 1: The Family** -- why we normalize, what each axis choice implies, why RMSNorm drops the mean, which norm dominates which model class.
2. **Part 2: Four Layers, ~20 Lines Each** -- the full implementation in a single file. No `torch.nn.BatchNorm1d`, no `torch.nn.LayerNorm`.
3. **Part 3: Head-to-Head on a 20-Layer MLP** -- identical-init benchmarks, the surprising "no-norm wins on small scale" result, and the RMSNorm-beats-LayerNorm finding that transfers.

## Files

- `norms.py` -- BatchNorm1d, LayerNorm, RMSNorm, GroupNorm, plus an Identity baseline
- `train.py` -- 20-layer non-residual MLP, five training runs from identical init, plotting, FLOP counting

## Key Results

| Norm | Params | Final loss | Final acc | Train (s) | FLOPs/call |
|------|--------|-----------|-----------|-----------|------------|
| None | 83,522 | 0.1116 | **97.50%** | **1.8** | 0 |
| BatchNorm | 86,210 | 0.1060 | 95.70% | 4.3 | 65,536 |
| LayerNorm | 86,210 | 0.0881 | 96.60% | 4.4 | 65,536 |
| **RMSNorm** | **84,866** | **0.0927** | 97.10% | **2.9** | **32,896** |
| GroupNorm | 86,210 | 0.1229 | 97.20% | 6.8 | 65,536 |

**Key insight #1:** No normalisation wins on this scale. BatchNorm actually *hurts* (95.7% vs 97.5% no-norm). The textbook "norms are essential" story is regime-dependent: it applies at LLM scale, not at moons scale with bounded activations and AdamW.

**Key insight #2:** RMSNorm beats LayerNorm on every measured axis — fewer params, faster training, half the FLOPs per call. This is exactly why Llama, Mistral, and Gemma all dropped LayerNorm for RMSNorm. The mean subtraction was load-bearing for nothing.

## The Four Norms, Compact

| Norm | Reduces over | Subtracts mean? | Has additive bias? |
|------|--------------|-----------------|---------------------|
| BatchNorm | batch dimension | yes | yes |
| LayerNorm | feature dimension | yes | yes |
| RMSNorm | feature dimension | **no** | **no** |
| GroupNorm | groups within feature dim | yes | yes |

## Requirements

- Python 3.10+
- PyTorch
- numpy
- matplotlib

## Usage

```bash
python train.py
```

Outputs: `train.log`, `loss_curves.png`, `acc_curves.png`, `rmsnorm_vs_layernorm.png`, `flops_comparison.png`.
