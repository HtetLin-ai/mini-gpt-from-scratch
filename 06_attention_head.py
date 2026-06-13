import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionHead(nn.Module):

    def __init__(self, embed_dim):
        super().__init__()

        self.query = nn.Linear(
            embed_dim,
            embed_dim,
            bias=False
        )

        self.key = nn.Linear(
            embed_dim,
            embed_dim,
            bias=False
        )

        self.value = nn.Linear(
            embed_dim,
            embed_dim,
            bias=False
        )

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.T

        mask = torch.tril(
            torch.ones(
                x.shape[0],
                x.shape[0]
            )
        )

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        weights = F.softmax(
            scores,
            dim=-1
        )

        out = weights @ V

        return out
    
x = torch.randn(
    4,
    8
)

head = AttentionHead(
    embed_dim=8
)

out = head(x)

print(out.shape)