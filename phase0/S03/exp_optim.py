import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from deep_nn import init_params, forward, backward, compute_cost
from optim import random_mini_batches, init_state, update_sgd, update_momentum, update_adam

def train(X, Y, params, update, lr, batch_size, n_epochs, seed=0):
    rng = np.random.default_rng(seed)
    state = {"v": init_state(params), "s": init_state(params)}
    t = 0
    costs = []
    for epoch in range(n_epochs):
        for X_b, Y_b in random_mini_batches(X, Y, batch_size, rng):
            AL, caches = forward(X_b, params)
            grads = backward(AL, Y_b, caches, params)
            t += 1
            params = update(params, grads, state, lr, t)
        costs.append(compute_cost(forward(X, params)[0], Y))
    return params, costs, t

def accuracy(X, Y, params):
    return np.mean((forward(X, params)[0] > 0.5) == Y)

if __name__ == "__main__":
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
    X, Y = X.T, y.reshape(1, -1)
    X_train, Y_train = X[:, :800], Y[:, :800]
    X_test, Y_test = X[:, 800:], Y[:, 800:]

    dims = [2, 32, 32, 32, 32, 1]
    configs = {
        "GD, batch complet": (update_sgd, 0.01, 800),
        "SGD, batch 64": (update_sgd, 0.01, 64),
        "momentum, batch 64": (update_momentum, 0.01, 64),
        "Adam, batch 64": (update_adam, 0.001, 64),
    }
    results = {}
    for name, (update, lr, batch_size) in configs.items():
        params, costs, t = train(X_train, Y_train, init_params(dims), update, lr, batch_size, n_epochs=100)
        results[name] = costs
        print(f"{name:18s} | {t:5d} mises à jour | coût après 10 époques {costs[9]:.3f}, après 100 {costs[-1]:.3f} | test {accuracy(X_test, Y_test, params):.3f}")