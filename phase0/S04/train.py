import random
import numpy as np
from sklearn.datasets import make_moons
from engine import Value
from nn import MLP

random.seed(1337); np.random.seed(1337)
X, y = make_moons(n_samples=100, noise=0.1)
y = y * 2 - 1                       # labels -1 / +1

model = MLP(2, [16, 16, 1])
print("paramètres :", len(model.parameters()))

def loss_fn():
    scores = [model(list(map(Value, xi))) for xi in X]
    losses = [(1 + -yi * si).relu() for yi, si in zip(y, scores)]   # hinge
    data_loss = sum(losses) * (1.0 / len(losses))
    alpha = 1e-4
    reg_loss = alpha * sum(p * p for p in model.parameters())       # L2 (S03)
    acc = sum((si.data > 0) == (yi > 0) for yi, si in zip(y, scores)) / len(y)
    return data_loss + reg_loss, acc

for k in range(100):
    loss, acc = loss_fn()
    model.zero_grad()
    loss.backward()
    lr = 1.0 - 0.9 * k / 100
    for p in model.parameters():
        p.data -= lr * p.grad
    if k % 10 == 0 or k == 99:
        print(f"pas {k:3d}  loss {loss.data:.4f}  précision {acc:.0%}")
