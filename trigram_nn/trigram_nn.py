# Trigram softmax classifier in pure PyTorch tensor math
# Next char is predicted from the previous two chars using a single linear layer

import torch
import torch.nn.functional as F
from pathlib import Path

# Load data
names_path = Path(__file__).resolve().parents[1] / "names.txt"
words = open(names_path, "r", encoding="utf-8").read().splitlines()

# Vocabulary with '.' as index 0
chars = sorted(list(set("".join(words))))
stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 1..26
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
V = len(stoi)  # should be 27

# Build trigram dataset
# context length = 2
# X holds two indices per sample
# y holds next char index
xs, ys = [], []
for w in words:
    chs = [".", "."] + list(w) + ["."]
    for i in range(len(chs) - 2):
        c1, c2, c3 = chs[i], chs[i + 1], chs[i + 2]
        xs.append([stoi[c1], stoi[c2]])
        ys.append(stoi[c3])

X = torch.tensor(xs, dtype=torch.long)           # [N, 2]
y = torch.tensor(ys, dtype=torch.long)           # [N]

# Train and val split
g = torch.Generator().manual_seed(42)
perm = torch.randperm(X.size(0), generator=g)
n_train = int(0.8 * X.size(0))
ix_tr, ix_val = perm[:n_train], perm[n_train:]
Xtr, ytr = X[ix_tr], y[ix_tr]
Xval, yval = X[ix_val], y[ix_val]


# Model
# Single linear layer from one-hot(context of 2) to logits over V
# logits = one_hot(X) @ W + b
# W: [2V, V], b: [V]
W = torch.randn((2 * V, V), generator=g, requires_grad=True)
b = torch.zeros(V, requires_grad=True)

def forward_logits(Xidx):
    # one-hot encode both context positions then flatten
    oh = F.one_hot(Xidx, num_classes=V).float()   # [N, 2, V]
    Xflat = oh.view(oh.shape[0], 2 * V)           # [N, 2V]
    return Xflat @ W + b                          # [N, V]

# Training
lr = 0.1
steps = 300

for step in range(steps):
    logits = forward_logits(Xtr)
    loss = F.cross_entropy(logits, ytr)

    W.grad = None
    b.grad = None
    loss.backward()
    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    if step % 50 == 0 or step == steps - 1:
        with torch.no_grad():
            val_loss = F.cross_entropy(forward_logits(Xval), yval)
        print(f"step {step:3d} | train {loss.item():.4f} | val {val_loss.item():.4f}")

# Sampling
def sample(n=10, seed=2147483647):
    g2 = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        name = []
        c1, c2 = 0, 0
        while True:
            ctx = torch.tensor([[c1, c2]], dtype=torch.long)
            logits = forward_logits(ctx)
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g2).item()
            if ix == 0:
                break
            name.append(itos[ix])
            c1, c2 = c2, ix
        out.append("".join(name))
    return out

for s in sample(10):
    print(s)
