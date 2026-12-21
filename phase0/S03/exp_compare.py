import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from deep_nn import init_params
from optim import init_state, update_sgd, update_momentum, update_adam
from exp_optim import train
 
def valley_path(update, lr, n_steps=100, start=(0.3, 1.0)):
    H = np.array([100.0, 1.0])                     # J(a, b) = 0.5 * (100 a² + b²)
    params = {"w": np.array(start)}
    state = {"v": init_state(params), "s": init_state(params)}
    path = [params["w"].copy()]
    for t in range(1, n_steps + 1):
        grads = {"dw": H * params["w"]}            # gradient exact : (100 a, b)
        params = update(params, grads, state, lr, t)
        path.append(params["w"].copy())
    path = np.array(path)
    costs = 0.5 * (H * path ** 2).sum(axis=1)
    return path, costs
 
if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
 
    # 1. La vallée étroite
    aa, bb = np.meshgrid(np.linspace(-0.4, 0.4, 200), np.linspace(-0.6, 1.1, 200))
    axes[0].contour(aa, bb, 0.5 * (100 * aa ** 2 + bb ** 2), levels=20, cmap="Greys", linewidths=0.5)
    valley = {
        "SGD, lr = 0.019": (update_sgd, 0.019),
        "momentum, lr = 0.2": (update_momentum, 0.2),
        "Adam, lr = 0.05": (update_adam, 0.05),
    }
    for name, (update, lr) in valley.items():
        path, costs = valley_path(update, lr)
        print(f"vallée | {name:20s} | coût après 20 pas {costs[20]:.1e}, après 100 pas {costs[100]:.1e}")
        axes[0].plot(path[:, 0], path[:, 1], ".-", markersize=3, linewidth=0.8, label=name)
    axes[0].plot(0, 0, "k*", markersize=12)
    axes[0].set_xlabel("a (raide)"); axes[0].set_ylabel("b (plat)"); axes[0].legend()
    axes[0].set_title("Vallée J = ½(100a² + b²), 100 pas")
 
    # 2. make_moons : coût par époque
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
    X, Y = X.T, y.reshape(1, -1)
    X_train, Y_train = X[:, :800], Y[:, :800]
    dims = [2, 32, 32, 32, 32, 1]
    configs = {
        "GD, batch complet": (update_sgd, 0.01, 800),
        "SGD, batch 64": (update_sgd, 0.01, 64),
        "momentum, batch 64": (update_momentum, 0.01, 64),
        "Adam, batch 64": (update_adam, 0.001, 64),
    }
    for name, (update, lr, batch_size) in configs.items():
        _, costs, _ = train(X_train, Y_train, init_params(dims), update, lr, batch_size, n_epochs=100)
        axes[1].plot(np.arange(1, 101), costs, label=name)
    axes[1].set_yscale("log"); axes[1].set_xlabel("époque"); axes[1].set_ylabel("coût (train)")
    axes[1].legend(); axes[1].set_title("make_moons, [2, 32, 32, 32, 32, 1]")
 
    # 3. Sensibilité au taux d'apprentissage
    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    for name, update in [("SGD, batch 64", update_sgd), ("Adam, batch 64", update_adam)]:
        finals = []
        for lr in lrs:
            _, costs, _ = train(X_train, Y_train, init_params(dims), update, lr, 64, n_epochs=100)
            finals.append(costs[-1])
        print(f"lr     | {name:15s} |", " ".join(f"{c:.3f}" for c in finals))
        axes[2].plot(lrs, finals, "o-", label=name)
    axes[2].set_xscale("log"); axes[2].set_ylim(0, 0.8)
    axes[2].set_xlabel("taux d'apprentissage"); axes[2].set_ylabel("coût après 100 époques")
    axes[2].legend(); axes[2].set_title("Sensibilité au lr")
 
    plt.tight_layout()
    plt.savefig("s03_compare.png")
    plt.show()
 