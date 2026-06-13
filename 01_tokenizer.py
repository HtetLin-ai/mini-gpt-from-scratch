# 01_tokenizer.py

text = "hello world"

chars = sorted(list(set(text)))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encoded = [stoi[ch] for ch in text]
decoded = "".join([itos[i] for i in encoded])

print("chars:", chars)
print("stoi:", stoi)
print("encoded:", encoded)
print("decoded:", decoded)