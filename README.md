# Mini-GPT from Scratch (PyTorch)

**English** | [简体中文](README_zh.md)

From-scratch PyTorch implementation of a decoder-only Transformer (`SelfAttentionHead → MultiHeadAttention → Pre-LN TransformerBlock → MiniGPT`) trained on Tiny Shakespeare, together with controlled mechanism verification experiments for attention scaling and causal masking.

## Architecture & Experimental Protocol
- **Core Modules** (`mini_attention.py`, `mini_gpt.py`):
  - Causal `SelfAttentionHead` (`Q/K/V` projections, $1/\sqrt{d_k}$ scaling, lower-triangular `-inf` mask via `register_buffer`).
  - `MultiHeadAttention` (`nn.ModuleList` parallel heads + output projection) and **Pre-LN** `TransformerBlock` (`LayerNorm → Attn → Residual`, `LayerNorm → FFN(4×, GELU) → Residual`).
  - Character-level `MiniGPT` (`vocab_size=65, d_model=64, num_heads=4, n_layers=3, max_seq_len=64, dropout=0.1`) with autoregressive sampling (`generate`).
- **Zero-Leakage Split**: Strict chronological **8:1:1** split (`train 80% / val 10% / locked test 10%`) to prevent adjacent context overlap.
- **Training Setup**: `1,000` steps, `batch_size=64`, `block_size=64`, `AdamW (lr=3e-3, weight_decay=1e-2)`, `seed=42`, trained on Apple Silicon (`mps`), best checkpoint selected by validation loss (`copy.deepcopy`).

## Mechanism Verification (`verify_mechanism.py`)

### 1. Why Scale by $1/\sqrt{d_k}$? (`d_k = 512`, `seed = 42`)
| Setting | `scores.std()` | `softmax[0, 0]` Distribution |
| :--- | :---: | :--- |
| Unscaled ($QK^\top$) | `19.8153` | `[1.0000, 0.0000, 0.0000, 0.0000, 0.0000]` (saturated) |
| Scaled ($QK^\top / \sqrt{d_k}$) | `0.8757` | `[0.4784, 0.1939, 0.0885, 0.0336, 0.2056]` (healthy) |

### 2. Causal Mask Leak Test (Perturb 5th Future Token to `999.0`)
| Mask Mode | Max Output Diff on First 4 Tokens | Leakage |
| :--- | :---: | :--- |
| `neg_inf` (fill `-inf`) | **`0.000000`** | None |
| `zero` (fill `0.0`) | `322.783661` | Severe ($e^0 = 1$) |
| `none` (no mask) | `1481.233398` | Complete |

## Training & Locked Test Results (Tiny Shakespeare)
Untrained random baseline: $\text{Loss} \approx \ln 65 \approx 4.17$, $\text{PPL} \approx 65.0$.

| Step | Train Loss | Val Loss | Val PPL |
| :---: | :---: | :---: | :---: |
| 200 | 2.2201 | 2.2704 | 9.68 |
| 400 | 1.9168 | 2.0081 | 7.45 |
| 600 | 1.8184 | 1.8847 | 6.58 |
| 800 | 1.6438 | 1.8186 | 6.16 |
| 1000 | 1.6581 | **1.7434** | **5.72** |

- **Locked Test Set (50 batches, best checkpoint)**: **Test Loss = `1.8964` | Test PPL = `6.66`**

### Sample Generation (Before vs. After 1,000 Steps)
**Before training:**
```text
X;wEkBo
CgtKRvGnMHZ$i.AWl,LKeonSEavIST -r.-jdO' Sn3DduueUFp
```

**After training (best checkpoint, excerpt from 800 generated chars):**
```text
BRATHAM:
Your god book hear they beful the me rather,
Come my lady for it sweel thou wrone upon,
...
And, I am I prince and him, I son remone's insurity indeem thro'ne
Worth you.

HAMING:
O, I you wage,
For this chardom and what titly did, you, unce would.

GLOUCESTER:
I'll and, my lay, whalse they citiman' the chipe
Say't; what he name you
```

## Quick Start
```bash
pip install -r requirements.txt
mkdir -p data
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tiny_shakespeare.txt
python verify_mechanism.py
python mini_gpt.py
```

## Note
All core model modules (`SelfAttentionHead`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `MiniGPT`), training/evaluation loops, and mechanism verification scripts were written by hand in PyTorch under AI guidance as a self-study exercise. AI tools assisted with conceptual Q&A, debugging guidance, and README documentation.
