import math
import torch
from torch import nn
from torch.utils.data import DataLoader
from p4_mnist import train_ds, test_ds, train_epoch, evaluate, device

# --- A. Les briques ---
class MyLinear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * math.sqrt(2 / n_in))   # He, S03
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.weight.T + self.bias

class MyReLU(nn.Module):
    def forward(self, x):
        return x * (x > 0)

class MyDropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p                                     # probabilité d'éteindre

    def forward(self, x):
        if not self.training:                          # réglé par train() / eval()
            return x
        mask = (torch.rand_like(x) > self.p).float()
        return x * mask / (1 - self.p)

def my_cross_entropy(logits, y):
    log_p = logits - logits.logsumexp(dim=1, keepdim=True)     # log du softmax
    return -log_p[torch.arange(len(y), device=y.device), y].mean()

# --- B. Le modèle ---
class MyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = MyLinear(784, 256)
        self.act = MyReLU()
        self.drop = MyDropout(0.2)
        self.fc2 = MyLinear(256, 10)

    def forward(self, x):
        x = x.flatten(1)
        return self.fc2(self.drop(self.act(self.fc1(x))))

# --- C. Vérifier contre PyTorch ---
def check():
    x, y = torch.randn(8, 784), torch.randint(0, 10, (8,))
    mine, ref = MyLinear(784, 10), nn.Linear(784, 10)
    mine.load_state_dict(ref.state_dict())             # mêmes poids des deux côtés
    l1 = my_cross_entropy(mine(x), y)
    l2 = nn.functional.cross_entropy(ref(x), y)
    l1.backward()
    l2.backward()
    assert torch.allclose(l1, l2)
    assert torch.allclose(mine.weight.grad, ref.weight.grad, atol=1e-6)
    assert torch.allclose(mine.bias.grad, ref.bias.grad, atol=1e-6)
    print("identique à PyTorch")

if __name__ == "__main__":
    torch.manual_seed(0)
    check()
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)
    model = MyMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print("paramètres :", sum(p.numel() for p in model.parameters()))
    for epoch in range(5):
        tr = train_epoch(model, train_dl, my_cross_entropy, opt)
        te, acc = evaluate(model, test_dl, my_cross_entropy)
        print(f"époque {epoch + 1} : train {tr:.4f}, test {te:.4f}, précision {100 * acc:.2f}%")