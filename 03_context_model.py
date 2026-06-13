# 03_context_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


text = "hello world " * 100

chars = sorted(list(set(text)))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encoded = [stoi[ch] for ch in text]
data = torch.tensor(encoded)

vocab_size = len(chars)
block_size = 4
embed_dim = 10


X = []
Y = []

for i in range(len(data) - block_size):
    X.append(data[i:i + block_size])
    Y.append(data[i + block_size])

X = torch.stack(X)
Y = torch.stack(Y)


class ContextLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size):
        super().__init__()

        self.block_size = block_size

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.linear = nn.Linear(
            embed_dim * block_size,
            vocab_size
        )

    def forward(self, idx, targets=None):
        emb = self.embedding(idx)

        emb = emb.view(
            emb.shape[0],
            -1
        )

        logits = self.linear(emb)

        if targets is None:
            loss = None
        else:
            loss = F.cross_entropy(
                logits,
                targets
            )

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[-self.block_size:]

            logits, loss = self(
                idx_cond.unsqueeze(0)
            )

            probs = F.softmax(
                logits,
                dim=-1
            )

            next_idx = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_idx[0]),
                dim=0
            )

        return idx


model = ContextLanguageModel(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.1
)

for step in range(200):
    logits, loss = model(X, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(step, loss.item())


start = torch.tensor([
    stoi["h"],
    stoi["e"],
    stoi["l"],
    stoi["l"]
])

generated = model.generate(
    start,
    max_new_tokens=20
)

generated_text = "".join(
    [itos[i.item()] for i in generated]
)

print(generated_text)