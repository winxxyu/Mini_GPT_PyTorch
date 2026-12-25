import copy
import math
import torch
import torch.nn as nn
from mini_attention import TransformerBlock

class MiniGPT(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 d_model: int = 64,
                 num_heads: int = 4,
                 n_layers: int = 2,
                 max_seq_len: int = 64,
                 dropout: float = 0.1
                ):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, num_heads, max_seq_len, dropout)
            for _ in range(n_layers)]
        )

        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        return logits

    def generate(self, idx, max_new_tokens: int):
        with torch.no_grad():
            for epochs in range(max_new_tokens):
                idx_cond = idx[:, -self.max_seq_len:]
                logits = self(idx_cond)
                last_logits = logits[:, -1, :]
                probs = torch.softmax(last_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_token], dim=1)
            return idx

def get_batch(data_split, batch_size, block_size, device):
    ix = torch.randint(0, len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([data_split[i+1 : i+1+block_size] for i in ix]).to(device)
    return x, y


def run_gpt(device: str):
    text = open("data/tiny_shakespeare.txt", "r", encoding="utf-8").read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[c] for c in s]

    def decode(ids):
        return "".join([itos[n] for n in ids])
    
    data = torch.tensor(encode(text), dtype=torch.long)
    n1 = int(0.8 * len(data))
    n2 = int(0.9 * len(data))
    train_set = data[:n1]
    val_set = data[n1:n2]
    test_set = data[n2:]

    torch.manual_seed(42)
    model = MiniGPT(vocab_size=vocab_size, n_layers=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    gen = model.generate(start, max_new_tokens=100)
    print("训练前：", decode(gen[0].tolist()))

    best_val_loss = float("inf")
    best_state = None

    for step in range(1, 1001):
        model.train()
        Xb, yb = get_batch(train_set, batch_size=64, block_size=64, device=device)
        optimizer.zero_grad()
        logits = model(Xb)
        loss = criterion(logits.reshape(-1, vocab_size), yb.reshape(-1))
        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for _ in range(20):
                    Xvb, yvb = get_batch(val_set, batch_size=64, block_size=64,device=device)
                    val_logits = model(Xvb)
                    val_loss = criterion(val_logits.reshape(-1, vocab_size), yvb.reshape(-1)).item()
                    val_loss_sum += val_loss
            val_loss = val_loss_sum / 20

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

            print(
                f"Step {step}/1000 | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss:.4f} |"
                f"Val PPL: {math.exp(val_loss):.2f}"
                )
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_loss_sum = 0.0
        for _ in range(50):
            Xtb, ytb = get_batch(test_set, batch_size=64, block_size=64,device=device)
            test_logits = model(Xtb)
            test_loss = criterion(test_logits.reshape(-1, vocab_size), ytb.reshape(-1)).item()
            test_loss_sum += test_loss
        test_loss = test_loss_sum / 50
        print(
            f"Test Loss: {test_loss:.4f} | "
            f"Test PPL: {math.exp(test_loss):.2f}"
        )

    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    gen = model.generate(start, max_new_tokens=800)
    print("训练后：", decode(gen[0].tolist()))

if __name__ == "__main__":
    gpt1 = MiniGPT(vocab_size=50, d_model=32, max_seq_len=16)
    x1 = torch.randint(0, 50, (2, 10))
    out1 = gpt1(x1)
    print(f"out1.shape: {out1.shape}")
    assert out1.shape == (2, 10, 50)

    start = torch.zeros((1, 1), dtype=torch.long)
    out2 = gpt1.generate(start, max_new_tokens=25)
    print(f"out2.shape: {out2.shape}")
    assert out2.shape == (1, 26)

    print(sum(p.numel() for p in gpt1.parameters()))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device:", device)

    run_gpt(device)   