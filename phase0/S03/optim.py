import numpy as np

def random_mini_batches(X, Y, batch_size=64, rng=None):
    m = X.shape[1]
    perm = rng.permutation(m)
    X_shuf, Y_shuf = X[:, perm], Y[:, perm]
    batches = []
    for start in range(0, m, batch_size):
        end = start + batch_size
        batches.append((X_shuf[:, start:end], Y_shuf[:, start:end]))
    return batches

def init_state(params):
    return {key: np.zeros_like(value) for key, value in params.items()}

def update_sgd(params, grads, state, lr, t):
    for key in params:
        params[key] = params[key] - lr * grads["d" + key]
    return params

def update_momentum(params, grads, state, lr, t, beta=0.9):
    v = state["v"]
    for key in params:
        v[key] = beta * v[key] + (1 - beta) * grads["d" + key]
        params[key] = params[key] - lr * v[key]
    return params

def update_adam(params, grads, state, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    v, s = state["v"], state["s"]
    for key in params:
        g = grads["d" + key]
        v[key] = beta1 * v[key] + (1 - beta1) * g
        s[key] = beta2 * s[key] + (1 - beta2) * g ** 2
        v_hat = v[key] / (1 - beta1 ** t)
        s_hat = s[key] / (1 - beta2 ** t)
        params[key] = params[key] - lr * v_hat / (np.sqrt(s_hat) + eps)
    return params