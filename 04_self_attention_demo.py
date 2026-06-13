import torch
import torch.nn as nn

x = torch.randn(4, 8)

query = nn.Linear(8, 8, bias=False)
key = nn.Linear(8, 8, bias=False)
value = nn.Linear(8, 8, bias=False)

Q = query(x)
K = key(x)
V = value(x)

print(Q.shape)
print(K.shape)
print(V.shape)

scores = Q @ K.T

print(scores)
print(scores.shape)

import torch.nn.functional as F

weights = F.softmax(scores, dim=-1)

print(weights)
print(weights.shape)

out = weights @ V

print(out)
print(out.shape)