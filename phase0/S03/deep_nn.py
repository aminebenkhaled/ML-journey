import numpy as np

def relu(z):
    return np.maximum(0,z)

def sigmoid(z):
    return 1/(1+np.exp(-z))

def init_params(layer_dims, seed=0, method="he"):
    rng = np.random.default_rng(seed)
    params = {}
    for l in range(1, len(layer_dims)):
        n_in, n_out = layer_dims[l - 1], layer_dims[l]
        if method == "zeros":
            W = np.zeros((n_out, n_in))
        elif method == "small":
            W = rng.standard_normal((n_out, n_in)) * 0.01
        elif method == "large":
            W = rng.standard_normal((n_out, n_in)) * 10
        elif method == "he":
            W = rng.standard_normal((n_out, n_in)) * np.sqrt(2 / n_in)
        else:
            raise ValueError(f"méthode inconnue : {method}")
        params[f"W{l}"] = W
        params[f"b{l}"] = np.zeros((n_out, 1))
    return params




def forward(X, params, keep_prob=1.0, rng=None):
    L = len(params) // 2
    A = X
    caches = []
    for l in range(1, L + 1):
        A_prev = A
        Z = params[f"W{l}"] @ A_prev + params[f"b{l}"]
        if l == L:
            A = sigmoid(Z)
            D = None
        else:
            A = relu(Z)
            D = None
            if keep_prob < 1.0:
                D = rng.random(A.shape) < keep_prob
                A = A * D / keep_prob
        caches.append((A_prev, Z, D))
    return A, caches

def compute_cost(AL, Y, params=None, lambd=0.0, eps=1e-12):
    m = Y.shape[1]
    AL = np.clip(AL, eps, 1 - eps)
    cost = -np.sum(Y * np.log(AL) + (1 - Y) * np.log(1 - AL)) / m
    if lambd > 0:
        L = len(params) // 2
        cost += lambd / (2 * m) * sum(np.sum(params[f"W{l}"] ** 2) for l in range(1, L + 1))
    return cost

def backward(AL, Y, caches, params, lambd=0.0, keep_prob=1.0):
    grads = {}
    L = len(caches)
    m = Y.shape[1]
    for l in range(L, 0, -1):
        A_prev, Z, D = caches[l - 1]
        if l == L:
            dZ = AL - Y
        else:
            if D is not None:
                dA = dA * D / keep_prob
            dZ = dA * (Z > 0)
        grads[f"dW{l}"] = dZ @ A_prev.T / m + lambd / m * params[f"W{l}"]
        grads[f"db{l}"] = np.sum(dZ, axis=1, keepdims=True) / m
        dA = params[f"W{l}"].T @ dZ
    return grads

def update_params(params, grads, lr):
    for key in params:
        params[key] = params[key] - lr * grads["d" + key]
    return params



def grad_check(X, Y, params, eps=1e-7):
    AL, caches = forward(X, params)
    grads = backward(AL, Y, caches, params)
    num, ana = [], []
    for key in params:
        P = params[key]
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps
            J_plus = compute_cost(forward(X, params)[0], Y)
            P[idx] = old - eps
            J_minus = compute_cost(forward(X, params)[0], Y)
            P[idx] = old
            num.append((J_plus - J_minus) / (2 * eps))
            ana.append(grads["d" + key][idx])
    num, ana = np.array(num), np.array(ana)
    return np.linalg.norm(num - ana) / (np.linalg.norm(num) + np.linalg.norm(ana))



if __name__=="__main__": 
    rng=np.random.default_rng(seed=1)
    layer_dims=[4,5,3,1]
    X=rng.standard_normal((4,10))
    Y= (rng.random((1,10))>0.5).astype(float)

    params = init_params(layer_dims)
    for k, v in params.items():
        print(k, v.shape)
    AL, caches = forward(X, params)
    print("AL :", AL.shape, "| coût :", compute_cost(AL, Y))

    grads = backward(AL, Y, caches, params)
    for k, v in grads.items():
        print(k, v.shape)

    for i in range(1001):
        AL, caches = forward(X, params)
        if i % 200 == 0:
            print(f"itération {i:4d} | coût : {compute_cost(AL, Y):.4f}")
        grads = backward(AL, Y, caches, params)
        params = update_params(params, grads, lr=0.1)


        
    params = init_params(layer_dims)
    print(f"b = 0       : {grad_check(X, Y, params):.2e}")
    for l in range(1, len(layer_dims)):
        params[f"b{l}"] = 0.1 * rng.standard_normal(params[f"b{l}"].shape)
    print(f"b aléatoire : {grad_check(X, Y, params):.2e}")