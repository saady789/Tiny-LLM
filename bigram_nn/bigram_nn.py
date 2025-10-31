# Bigram model using a tiny neural net with PyTorch tensors
# Reads ../names.txt and samples a few names

import torch
import torch.nn.functional as F
from pathlib import Path

def load_words():
    names_path = Path(__file__).resolve().parents[1] / "names.txt"
    with open(names_path, "r", encoding="utf-8") as f:
        return f.read().splitlines()

def build_vocab(words):
    chars = sorted(list(set("".join(words))))
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 1..26
    stoi["."] = 0                                     # 0 is start and end
    itos = {i: s for s, i in stoi.items()}
    vocab = len(stoi)                                 # should be 27
    return stoi, itos, vocab

def build_xy(words, stoi):
    xs, ys = [], []
    for w in words:
        chs = ["."] + list(w) + ["."]
        for c1, c2 in zip(chs, chs[1:]):
            xs.append(stoi[c1])
            ys.append(stoi[c2])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

def train_bigram_linear(xs, ys, vocab, steps=200, lr=50.0, seed=2147483647, weight_decay=0.01):
    g = torch.Generator().manual_seed(seed)
    # Single weight matrix W gives logits for next char from current char one hot
    W = torch.randn((vocab, vocab), generator=g, requires_grad=True)

    for k in range(steps):
        xenc = F.one_hot(xs, num_classes=vocab).float()    # [N, vocab]
        logits = xenc @ W                                   # [N, vocab]
        counts = logits.exp()
        probs = counts / counts.sum(dim=1, keepdim=True)
        # Cross entropy 
        loss = -probs[torch.arange(xs.nelement()), ys].log().mean()
        # L2 regularization 
        loss = loss + weight_decay * (W**2).mean()

        W.grad = None
        loss.backward()
        with torch.no_grad():
            W += -lr * W.grad

        if k % 20 == 0 or k == steps - 1:
            print(f"step {k:3d}  loss {loss.item():.4f}")

    return W

def sample_with_W(W, itos, num=10, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    out = []
    vocab = W.size(0)
    for _ in range(num):
        name = []
        ix = 0
        while True:
            xenc = F.one_hot(torch.tensor([ix]), num_classes=vocab).float()
            logits = xenc @ W
            counts = logits.exp()
            p = counts / counts.sum(dim=1, keepdim=True)
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            if ix == 0:
                break
            name.append(itos[ix])
        out.append("".join(name))
    return out

def main():
    words = load_words()
    stoi, itos, vocab = build_vocab(words)
    xs, ys = build_xy(words, stoi)
    W = train_bigram_linear(xs, ys, vocab, steps=200, lr=50.0)

    for s in sample_with_W(W, itos, num=10):
        print(s)

if __name__ == "__main__":
    main()
