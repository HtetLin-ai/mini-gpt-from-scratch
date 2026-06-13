import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(4,8)

query = nn.Linear(8, 8, bias=False)
key = nn.Linear(8, 8, bias=False)
value = nn.Linear(8, 8, bias=False)

Q = query(x)
K = key(x)
V = value(x)

scores = Q @ K.T

mask = torch.tril(
    torch.ones(4,4)
)

scores = scores.masked_fill(
    mask == 0,
    float('-inf')
)

print(scores)

weights = F.softmax(
    scores,
    dim=-1
)

print(weights)