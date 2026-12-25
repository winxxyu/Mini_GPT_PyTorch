import torch
import torch.nn as nn

torch.manual_seed(42)
d_k = 512
Q = torch.randn(1, 5, d_k)
K = torch.randn(1, 5, d_k)
s_raw = Q @ K.transpose(-2, -1)
s_scaled = s_raw / (d_k ** 0.5)

print(
    f"s_raw    std: {s_raw.std().item():.4f} | "
    f"softmax[0, 0]: {torch.round(torch.softmax(s_raw, dim=-1)[0, 0], decimals=4).tolist()}"
)
print(
    f"s_scaled std: {s_scaled.std().item():.4f} | "
    f"softmax[0, 0]: {torch.round(torch.softmax(s_scaled, dim=-1)[0, 0], decimals=4).tolist()}"
)


class TestHead(nn.Module):
    def __init__(self, d_model: int, head_size: int, max_seq_len: int = 64, mask_mode: str = "neg_inf"):
        super().__init__()

        self.query = nn.Linear(d_model, head_size, bias=False)
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(max_seq_len, max_seq_len))
        )
        self.head_size = head_size
        self.mask_mode = mask_mode

    def forward(self, x):
        B, T, D = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        scores = Q @ K.transpose(-2, -1) / (self.head_size ** 0.5)

        if self.mask_mode == "neg_inf":
            scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        elif self.mask_mode == "zero":
            scores = scores.masked_fill(self.tril[:T, :T] == 0, 0.0)

        weights = torch.softmax(scores, dim=-1)

        return weights @ V

x1 = torch.randn(1, 5, 32)
x2 = x1.clone()
x2[:, 4, :] = 999.0
base = TestHead(32, 8, mask_mode="neg_inf")

for mode in ["neg_inf", "zero", "none"]:
    head = TestHead(32, 8, mask_mode=mode)
    head.load_state_dict(base.state_dict())
    y1 = head(x1)
    y2 = head(x2)
    diff = torch.max(torch.abs(y1[:, :4, :] - y2[:, :4, :])).item()
    print(f"[{mode}] max diff on first 4 tokens: {diff:.6f}")
