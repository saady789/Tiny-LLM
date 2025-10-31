# Bigram model using counts with PyTorch tensors
# Reads ../names.txt and samples a few names

import torch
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

def build_count_matrix(words, stoi, vocab):
    N = torch.zeros((vocab, vocab), dtype=torch.int32)
    for w in words:
        chs = ["."] + list(w) + ["."]
        for c1, c2 in zip(chs, chs[1:]):
            i = stoi[c1]
            j = stoi[c2]
            N[i, j] += 1
    return N

def laplace_row_normalize(N):
    # (N + 1) then row normalize to probabilities
    P = (N + 1).float()
    P /= P.sum(dim=1, keepdim=True)
    return P

def sample_names(P, itos, num=10, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(num):
        name = []
        ix = 0
        while True:
            p = P[ix]
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            if ix == 0:
                break
            name.append(itos[ix])
        out.append("".join(name))
    return out

def main():
    words = load_words()
    stoi, itos, vocab = build_vocab(words)
    N = build_count_matrix(words, stoi, vocab)
    P = laplace_row_normalize(N)

    # Print a quick sanity check and sample names
    print(f"vocab size: {vocab}, total bigram counts: {int(N.sum())}")
    for s in sample_names(P, itos, num=10):
        print(s)

if __name__ == "__main__":
    main()
