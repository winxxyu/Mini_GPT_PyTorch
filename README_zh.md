# 从零实现 Mini-GPT（PyTorch）

[English](README.md) | **简体中文**

基于 PyTorch 从零实现的 Decoder-only Transformer（`SelfAttentionHead → MultiHeadAttention → Pre-LN TransformerBlock → MiniGPT`），在 Tiny Shakespeare 数据集上进行训练，并附带针对注意力缩放与因果掩码的对照机制验证实验。

## 架构与实验协议

- **核心模块**（`mini_attention.py`、`mini_gpt.py`）：
  - 因果 `SelfAttentionHead`（`Q/K/V` 线性投影、 $1/\sqrt{d_k}$ 缩放，以及通过 `register_buffer` 注册的下三角 `-inf` 掩码）。
  - `MultiHeadAttention`（基于 `nn.ModuleList` 的并行多头注意力与输出投影）以及 **Pre-LN** `TransformerBlock`（`LayerNorm → Attn → Residual`、`LayerNorm → FFN(4×, GELU) → Residual`）。
  - 字符级 `MiniGPT`（`vocab_size=65, d_model=64, num_heads=4, n_layers=3, max_seq_len=64, dropout=0.1`），支持自回归采样生成（`generate`）。
- **零泄露数据划分**：按时间顺序严格采用 **8:1:1** 划分（`训练集 80% / 验证集 10% / 锁定测试集 10%`），避免相邻上下文重叠导致数据泄露。
- **训练配置**：`1,000` 步，`batch_size=64`，`block_size=64`，`AdamW (lr=3e-3, weight_decay=1e-2)`，`seed=42`，在 Apple Silicon（`mps`）上训练，依据验证集损失选取最优权重（`copy.deepcopy`）。

## 机制验证（`verify_mechanism.py`）

### 1. 为什么要按 $1/\sqrt{d_k}$ 缩放？（`d_k = 512`，`seed = 42`）

| 实验设置 | `scores.std()` | `softmax[0, 0]` 分布 |
| :--- | :---: | :--- |
| 未缩放 ($QK^\top$) | `19.8153` | `[1.0000, 0.0000, 0.0000, 0.0000, 0.0000]`（饱和） |
| 缩放后 ($QK^\top / \sqrt{d_k}$) | `0.8757` | `[0.4784, 0.1939, 0.0885, 0.0336, 0.2056]`（健康） |

### 2. 因果掩码泄露测试（将第 5 个未来 Token 扰动为 `999.0`）

| 掩码模式 | 前 4 个 Token 的最大输出差异 | 泄露情况 |
| :--- | :---: | :--- |
| `neg_inf`（填充 `-inf`） | **`0.000000`** | 无泄露 |
| `zero`（填充 `0.0`） | `322.783661` | 严重泄露 ($e^0 = 1$) |
| `none`（无掩码） | `1481.233398` | 完全泄露 |

## 训练与锁定测试集结果（Tiny Shakespeare）

未训练随机基线： $\text{Loss} \approx \ln 65 \approx 4.17$ ($\text{PPL} \approx 65.0$)

| Step | Train Loss | Val Loss | Val PPL |
| :---: | :---: | :---: | :---: |
| 200 | 2.2201 | 2.2704 | 9.68 |
| 400 | 1.9168 | 2.0081 | 7.45 |
| 600 | 1.8184 | 1.8847 | 6.58 |
| 800 | 1.6438 | 1.8186 | 6.16 |
| 1000 | 1.6581 | **1.7434** | **5.72** |

- **锁定测试集**（50 个 batch，最优权重）：**Test Loss = `1.8964` | Test PPL = `6.66`**

### 生成样本对比（训练前 vs. 训练 1,000 步后）

**训练前**：

```text
X;wEkBo
CgtKRvGnMHZ$i.AWl,LKeonSEavIST -r.-jdO' Sn3DduueUFp
```

**训练后**（最优权重，节选自生成的 800 个字符）：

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

## 快速开始

```bash
pip install -r requirements.txt
mkdir -p data
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tiny_shakespeare.txt
python verify_mechanism.py
python mini_gpt.py
```

## 说明

所有核心模型模块（`SelfAttentionHead`、`MultiHeadAttention`、`FeedForward`、`TransformerBlock`、`MiniGPT`）、训练/评估循环以及机制验证脚本均作为自学练习，在 AI 指导下使用 PyTorch 手写完成。AI 工具辅助完成了概念问答、调试指导与 README 文档编写。
