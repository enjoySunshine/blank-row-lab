import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(t):
    return " ".join(f"{float(v):.6f}" for v in t.flatten().tolist())

def show(tag, idx):
    w = Tensor([[0.5, -0.5], [0.2, 0.4], [1.0, -1.0], [0.3, 0.6]]).is_param_()
    eye = Tensor.eye(4)
    y = eye[idx] @ w
    loss = y.square().sum()
    got = float(loss.item())
    loss.backward()
    print(tag, "loss", f"{got:.6f}", "y", fmt(y), "gw", fmt(w.grad), "w3", fmt(w[3]), "dtype", y.dtype)

if __name__ == "__main__":
    show("mix", [0, 3, 2])
    show("full", [0, 1, 2])
