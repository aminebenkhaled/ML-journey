import numpy as np 
import time 

def sigmoid(z):
    return 1/(1 + np.exp(z))

def derivative_sigmoid(z): 
    s=sigmoid(z)

    return s/(1-s)

def normalize_rows(X):
    norms=np.linalg.norm(X,axis=1,keepdims=True)
    return X/norms

def softmax(X): 
    X_shift= X-np.max(X,axis=1 , keepdims=True)
    e=np.exp(X_shift)
    return e/np.sum(e,axis=1,keepdims=True)

def l1_loss(y_hat, y):
    return np.sum(np.abs(y - y_hat))

def l2_loss(y_hat, y):
    return np.sum((y - y_hat) ** 2)

if __name__=="__main__": 
    print(sigmoid(np.array([-1, 0, 1])))
    X = np.array([[0., 3., 4.], [1., 6., 4.]])
    print(normalize_rows(X))
    print(softmax(np.array([[1000., 1001., 1002.]])))


    a, b = np.random.rand(1_000_000), np.random.rand(1_000_000)
    t0 = time.time(); s = 0
    for i in range(len(a)):
        s += a[i] * b[i]
    t1 = time.time(); s2 = np.dot(a, b); t2 = time.time()
    print(f"boucle : {1000*(t1-t0):.1f} ms | np.dot : {1000*(t2-t1):.2f} ms")