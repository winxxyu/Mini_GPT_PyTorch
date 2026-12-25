import torch
import torch.nn as nn

class SelfAttentionHead(nn.Module):
    def __init__(self, d_model: int, head_size: int, max_seq_len: int = 64):
        super().__init__()

        self.query = nn.Linear(d_model, head_size, bias=False)
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)

        self.register_buffer(
            "tril", 
            torch.tril(torch.ones(max_seq_len, max_seq_len))
        )
        self.head_size = head_size

    def forward(self, x):
        B, T, D = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        scores = Q @ K.transpose(-2, -1) / (self.head_size ** 0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        
        return weights @ V

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 64):
        super().__init__()
        assert d_model % num_heads == 0
        head_size = d_model // num_heads

        self.heads = nn.ModuleList([
            SelfAttentionHead(
                d_model = d_model,
                head_size=head_size,
                max_seq_len=max_seq_len
            )
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads],dim=-1)) 
    
class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.feedforward(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads:int, max_seq_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, max_seq_len=max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

if __name__ == "__main__":
    x = torch.randn(4, 10, 32)
    out1 = SelfAttentionHead(32, 8)(x)
    print(f"out1.shape: {out1.shape}")
    assert out1.shape == (4, 10, 8)

    x_short = torch.randn(1, 4, 32)
    out2 = SelfAttentionHead(32, 8)(x_short)
    print(f"out2.shape: {out2.shape}")
    assert out2.shape == (1, 4, 8)

    x_multi = torch.randn(4, 10, 32)
    out3 = MultiHeadAttention(d_model=32, num_heads=4)(x_multi)
    print(f"out3.shape: {out3.shape}")
    assert out3.shape == (4, 10, 32)

    x_trans = torch.randn(4, 10, 32)
    out4 = TransformerBlock(d_model=32, num_heads=4)(x_trans)
    print(f"out4.shape: {out4.shape}")
    assert out4.shape == (4, 10, 32)

    transformerblock3 = nn.Sequential(*[TransformerBlock(d_model=32, num_heads=4) for _ in range(3)])
    out5 = transformerblock3(x_trans)
    print(f"out5.shape: {out5.shape}")
    assert out5.shape == (4, 10, 32)
    print(sum(p.numel() for p in transformerblock3.parameters()))