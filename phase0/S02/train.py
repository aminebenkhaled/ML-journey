import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from deep_NN import init_params, forward, backward, update_params, compute_cost

def train(X, Y, layer_dims, lr=0.5, n_iter=5000, seed=0):
    params = init_params(layer_dims, seed)
    costs = []
    for i in range(n_iter):
        AL, caches = forward(X, params)
        grads = backward(AL, Y, caches, params)
        params = update_params(params, grads, lr)
        if i % 100 == 0:
            costs.append(compute_cost(AL, Y))
        if i % 1000 == 0:
            print(f"  itération {i:5d} | coût : {costs[-1]:.4f}")
    return params, costs

def predict(X, params):
    AL, _ = forward(X, params)
    return (AL > 0.5).astype(float)

def accuracy(X, Y, params):
    return np.mean(predict(X, params) == Y)

def plot_boundary(ax, X, Y, params, title):
    x_min, x_max = X[0].min() - 0.5, X[0].max() + 0.5
    y_min, y_max = X[1].min() - 0.5, X[1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.vstack([xx.ravel(), yy.ravel()])
    zz = predict(grid, params).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm")
    ax.scatter(X[0], X[1], c=Y[0], cmap="coolwarm", s=8)
    ax.set_title(title)

if __name__ == "__main__":
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
    X, Y = X.T, y.reshape(1, -1)
    X_train, Y_train = X[:, :800], Y[:, :800]
    X_test, Y_test = X[:, 800:], Y[:, 800:]
    print("X_train :", X_train.shape, "| Y_train :", Y_train.shape)

    archis = {"logistique [2, 1]": [2, 1], "profond [2, 16, 8, 1]": [2, 16, 8, 1]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, dims in archis.items():
        print(name)
        params, costs = train(X_train, Y_train, dims)
        print(f"  train : {accuracy(X_train, Y_train, params):.3f} | test : {accuracy(X_test, Y_test, params):.3f}")
        axes[0].plot(np.arange(len(costs)) * 100, costs, label=name)
        plot_boundary(axes[1] if dims == [2, 1] else axes[2], X_test, Y_test, params, name)
    axes[0].set_xlabel("itération"); axes[0].set_ylabel("coût"); axes[0].legend()
    plt.tight_layout()
    plt.savefig("s02_moons.png")
    plt.show()