import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Hyperparameters
# -----------------------------
text = "hello world " * 100

chars = sorted(list(set(text)))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)
block_size = 4
embed_dim = 32
num_heads = 4


# -----------------------------
# Dataset
# -----------------------------
encoded = [stoi[ch] for ch in text]
data = torch.tensor(encoded)

X = []
Y = []

for i in range(len(data) - block_size):
    X.append(data[i:i + block_size])
    Y.append(data[i + 1:i + block_size + 1])

X = torch.stack(X)
Y = torch.stack(Y)


# -----------------------------
# Attention Head
# -----------------------------
class AttentionHead(nn.Module):
    def __init__(self, embed_dim, head_size):
        super().__init__()

        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)

        mask = torch.tril(torch.ones(T, T))

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        out = weights @ V

        return out


# -----------------------------
# Multi-Head Attention
# -----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        head_size = embed_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(embed_dim, head_size)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        return torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )


# -----------------------------
# Feed Forward Network
# -----------------------------
class FeedForward(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Transformer Block
# -----------------------------
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.attention = MultiHeadAttention(embed_dim, num_heads)
        self.feed_forward = FeedForward(embed_dim)

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x


# -----------------------------
# Mini GPT Model
# -----------------------------
class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.position_embedding = nn.Embedding(
            block_size,
            embed_dim
        )

        self.block = TransformerBlock(
            embed_dim,
            num_heads
        )

        self.lm_head = nn.Linear(
            embed_dim,
            vocab_size
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        pos_emb = self.position_embedding(
            torch.arange(T)
        )

        x = token_emb + pos_emb

        x = self.block(x)

        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(
                logits,
                targets
            )

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            next_idx = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_idx),
                dim=1
            )

        return idx


# -----------------------------
# Training
# -----------------------------
model = MiniGPT()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.01
)

for step in range(500):
    logits, loss = model(X, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(step, loss.item())


# -----------------------------
# Generation
# -----------------------------
start = torch.tensor([[stoi["h"]]])

generated = model.generate(
    start,
    max_new_tokens=40
)

text_out = "".join(
    [itos[i.item()] for i in generated[0]]
)

print(text_out)