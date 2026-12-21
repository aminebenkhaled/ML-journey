import torch

# --- A. Tenseurs ---
x = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
print(x.shape, x.dtype, x.device)
print(x.sum(dim=0))                       # dim = axis de NumPy
print(x.mean(dim=1, keepdim=True).shape)
print((x @ x.T).shape)
print(x.view(3, 2))                       # reshape sans copier

# --- B. Exercice 1 de S04, avec PyTorch ---
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
f = torch.tensor(-2.0, requires_grad=True)
e = a * b
d = e + c
L = d * f
L.backward()
print(L.item(), a.grad.item(), b.grad.item(), c.grad.item(), f.grad.item())
print(L.grad_fn)                          # le _backward de S04

# --- C. Une couche entière, un seul backward ---
torch.manual_seed(0)
m = 5
X = torch.randn(m, 3)                     # 5 exemples, 3 entrées
Y = torch.randn(m, 2)
W = torch.randn(3, 2, requires_grad=True)
B = torch.zeros(2, requires_grad=True)
P = X @ W + B
loss = ((P - Y) ** 2).mean()
loss.backward()
dP = 2 * (P - Y) / P.numel()              # la formule à la main
print(torch.allclose(W.grad, X.T @ dP), torch.allclose(B.grad, dP.sum(dim=0)))

# --- D. Mise à jour ---
with torch.no_grad():                     # ne pas enregistrer dans le graphe
    W -= 0.1 * W.grad
    B -= 0.1 * B.grad
W.grad.zero_()                            # zero_grad()
B.grad.zero_()
print(((X @ W + B - Y) ** 2).mean().item() < loss.item())