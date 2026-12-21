import torch
from torch import nn

torch.manual_seed(0)
X = torch.linspace(-3, 3, 200).unsqueeze(1)          # (200, 1) : 200 exemples, 1 entrée
Y = torch.sin(X) + 0.1 * torch.randn_like(X)         # (200, 1)

# --- A. Tout à la main ---
W1 = (torch.randn(1, 32) * 0.5).requires_grad_()
B1 = torch.zeros(32, requires_grad=True)
W2 = (torch.randn(32, 1) * 0.5).requires_grad_()
B2 = torch.zeros(1, requires_grad=True)
params = [W1, B1, W2, B2]

for step in range(1000):
    P = torch.tanh(X @ W1 + B1) @ W2 + B2            # 1. avant
    loss = ((P - Y) ** 2).mean()
    for p in params:                                 # 2. remise à zéro
        p.grad = None
    loss.backward()                                  # 3. arrière
    with torch.no_grad():                            # 4. mise à jour
        for p in params:
            p -= 0.1 * p.grad
print("à la main :", loss.item())

# --- B. La même chose avec nn.Module et torch.optim ---
class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))     # pas d'activation en sortie

def train(make_opt, steps=1000):
    torch.manual_seed(0)
    model = MLP(1, 32, 1)
    loss_fn = nn.MSELoss()
    opt = make_opt(model.parameters())
    for step in range(steps):
        loss = loss_fn(model(X), Y)                  # 1. avant
        opt.zero_grad()                              # 2. remise à zéro
        loss.backward()                              # 3. arrière
        opt.step()                                   # 4. mise à jour
    return model, loss.item()

model, l_sgd = train(lambda ps: torch.optim.SGD(ps, lr=0.1))
_, l_adam = train(lambda ps: torch.optim.Adam(ps, lr=0.01))
print("SGD :", l_sgd, " Adam :", l_adam)

for name, p in model.named_parameters():
    print(name, tuple(p.shape))
print("nombre de paramètres :", sum(p.numel() for p in model.parameters()))