import random
import numpy as np
from sklearn.datasets import make_moons
from engine import Value
from nn import MLP
 
random.seed(1337); np.random.seed(1337)
X, y = make_moons(n_samples=100, noise=0.1)       # labels 0 / 1, comme en S02
model = MLP(2, [16, 16, 1])
 
def loss_fn():
    scores = [model(list(map(Value, xi))) for xi in X]
    probs = [1 / (1 + (-s).exp()) for s in scores]                 # sigmoïde
    losses = [-(yi * p.log() + (1 - yi) * (1 - p).log())          # entropie croisée
              for yi, p in zip(y, probs)]
    data_loss = sum(losses) * (1.0 / len(losses))
    reg_loss = 1e-4 * sum(p * p for p in model.parameters())
    acc = sum((p.data > 0.5) == (yi == 1) for yi, p in zip(y, probs)) / len(y)
    return data_loss + reg_loss, acc
 
for k in range(100):
    loss, acc = loss_fn()
    model.zero_grad()
    loss.backward()
    lr = 0.5
    for p in model.parameters():
        p.data -= lr * p.grad
    if k % 10 == 0 or k == 99:
        print(f"pas {k:3d}  loss {loss.data:.4f}  précision {acc:.0%}")
 