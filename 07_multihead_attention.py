import torch
import torch.nn as nn
import torch.nn.functional as F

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
    
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        head_size = embed_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(embed_dim, head_size)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return out
    
x = torch.randn(2, 4, 8)

mha = MultiHeadAttention(
    embed_dim=8,
    num_heads=4
)

out = mha(x)

print(out.shape)