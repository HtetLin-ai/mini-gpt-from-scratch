# 02_bigram.py

import torch
import torch.nn as nn
import torch.nn.functional as F


text = "hello world"

chars = sorted(list(set(text)))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encoded = [stoi[ch] for ch in text]

data = torch.tensor(encoded)

x = data[:-1]
y = data[1:]

vocab_size = len(chars)


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):
        logits = self.embedding(idx)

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
            logits, loss = self(idx)

            logits = logits[-1, :]

            probs = F.softmax(logits, dim=-1)

            next_idx = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat((idx, next_idx), dim=0)

        return idx


model = BigramLanguageModel(vocab_size)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.1
)

for step in range(100):
    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        print(step, loss.item())


start = torch.tensor([stoi["h"]])

generated = model.generate(
    start,
    max_new_tokens=20
)

generated_text = "".join(
    [itos[i.item()] for i in generated]
)

print(generated_text)