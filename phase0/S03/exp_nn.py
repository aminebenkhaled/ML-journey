import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from deep_nn import init_params, forward, backward, update_params, compute_cost
 
def train(X, Y, X_test, Y_test, params, lr=0.3, n_iter=20000, lambd=0.0, keep_prob=1.0, seed=0):
    rng = np.random.default_rng(seed)
    train_costs, test_costs = [], []
    for i in range(n_iter):
        AL, caches = forward(X, params, keep_prob, rng)
        grads = backward(AL, Y, caches, params, lambd, keep_prob)
        params = update_params(params, grads, lr)
        if i % 200 == 0:
            train_costs.append(compute_cost(forward(X, params)[0], Y))
            test_costs.append(compute_cost(forward(X_test, params)[0], Y_test))
    return params, train_costs, test_costs
 
def accuracy(X, Y, params):
    AL, _ = forward(X, params)
    return np.mean((AL > 0.5) == Y)
 
def plot_boundary(ax, X, Y, params, title):
    xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
    grid = np.vstack([xx.ravel(), yy.ravel()])
    zz = (forward(grid, params)[0] > 0.5).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm")
    ax.scatter(X[0], X[1], c=Y[0], cmap="coolwarm", s=12, edgecolors="k")
    ax.set_title(title)
 
if __name__ == "__main__":
    X, y = make_moons(n_samples=1100, noise=0.35, random_state=0)
    X, Y = X.T, y.reshape(1, -1)
    X_train, Y_train = X[:, :100], Y[:, :100]
    X_test, Y_test = X[:, 100:], Y[:, 100:]
 
    dims = [2, 128, 128, 1]
    configs = {
        "sans régularisation": dict(),
        "L2 (λ = 0.3)": dict(lambd=100),
        "dropout (keep = 0.5)": dict(keep_prob=0.5),
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for k, (name, cfg) in enumerate(configs.items()):
        params, tr, te = train(X_train, Y_train, X_test, Y_test, init_params(dims), **cfg)
        print(f"{name:22s} | coût train {tr[-1]:.3f} | coût test {te[-1]:.3f} | "
              f"précision train {accuracy(X_train, Y_train, params):.3f} | test {accuracy(X_test, Y_test, params):.3f}")
        it = np.arange(len(te)) * 200
        line, = axes[0].plot(it, te, label=f"{name} (test)")
        axes[0].plot(it, tr, "--", color=line.get_color())
        plot_boundary(axes[k + 1], X_train, Y_train, params, name)
    axes[0].set_xlabel("itération"); axes[0].set_ylabel("coût"); axes[0].set_ylim(0, 1.5)
    axes[0].legend(); axes[0].set_title("trait plein : test, pointillés : train")
    plt.tight_layout()
    plt.savefig("s03_reg.png")
    plt.show()
 