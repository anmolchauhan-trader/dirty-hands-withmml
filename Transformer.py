import math
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "shakespeare.txt")

with open("shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

embedding_dim = 64
block_size = 8
embed = nn.Embedding(len(chars), embedding_dim)
pos_embed = nn.Embedding(block_size, embedding_dim)


class SelfAttention(nn.Module):
    def __init__(self, headsize, embedding_dim):
        super().__init__()
        self.qkv = nn.Linear(embedding_dim, headsize * 3, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, headsize, embedding_dim):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttention(headsize, embedding_dim) for _ in range(num_heads)])
        self.proj = nn.Linear(headsize * num_heads, embedding_dim)

    def forward(self, x):
        output = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(output)


class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        head_size = embed_dim // num_heads
        self.attn = MultiHeadAttention(num_heads, head_size, embed_dim)
        self.ffn = FeedForward(embed_dim)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x                                            


itos = {i: ch for ch, i in stoi.items()}


class GPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size, num_heads, num_layers):
        super().__init__()
        self.block_size = block_size
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(*[Block(embed_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embed(idx)
        pos = self.pos_embed(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


model = GPT(vocab_size=len(chars), embed_dim=64, block_size=8, num_heads=4, num_layers=4)

start = torch.zeros((1, 1), dtype=torch.long)
out = model.generate(start, max_new_tokens=50)
print("".join(itos[i] for i in out[0].tolist()))

device = "cuda" if torch.cuda.is_available() else "cpu"

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

batch_size = 32


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_val_loss(model, iters=50):
    model.eval()
    losses = []
    for _ in range(iters):
        xb, yb = get_batch("val")
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


model = GPT(vocab_size=len(chars), embed_dim=64, block_size=block_size, num_heads=4, num_layers=4).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

epochs = 5
steps_per_epoch = len(train_data) // (batch_size * block_size)

for epoch in range(epochs):
    total_loss = 0.0
    for step in range(steps_per_epoch):
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / steps_per_epoch
    val_loss = estimate_val_loss(model)
    print(f"epoch {epoch + 1}/{epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

start = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(start, max_new_tokens=300)
print("".join(itos[i] for i in out[0].tolist()))
