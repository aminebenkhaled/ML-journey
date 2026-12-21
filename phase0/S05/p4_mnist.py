import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# --- A. Choisir la machine ---
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()     # GPU des Mac Apple Silicon
          else "cpu")
print("device :", device)

# --- B. Les données (partie 3) ---
tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((0.1307,), (0.3081,))])
train_ds = datasets.MNIST("data", train=True, download=True, transform=tf)
test_ds = datasets.MNIST("data", train=False, download=True, transform=tf)

# --- C. Le modèle ---
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                 # (m, 1, 28, 28) -> (m, 784)
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),           # 10 scores bruts : les logits
        )

    def forward(self, x):
        return self.net(x)

# --- D. Un passage sur les données d'entraînement ---
def train_epoch(model, dl, loss_fn, opt):
    model.train()                         # active le dropout
    total = 0.0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        loss = loss_fn(model(xb), yb)     # 1. avant
        opt.zero_grad()                   # 2. remise à zéro
        loss.backward()                   # 3. arrière
        opt.step()                        # 4. mise à jour
        total += loss.item() * len(xb)
    return total / len(dl.dataset)

# --- E. L'évaluation ---
@torch.no_grad()                          # aucun graphe ici
def evaluate(model, dl, loss_fn):
    model.eval()                          # coupe le dropout
    total, correct = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    n = len(dl.dataset)
    return total / n, correct / n

if __name__ == "__main__":
    torch.manual_seed(0)
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)
    model = MLP().to(device)
    loss_fn = nn.CrossEntropyLoss()       # softmax + entropie croisée
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    te, acc = evaluate(model, test_dl, loss_fn)
    print(f"avant : test {te:.4f}, précision {100 * acc:.2f}%")
    for epoch in range(5):
        tr = train_epoch(model, train_dl, loss_fn, opt)
        te, acc = evaluate(model, test_dl, loss_fn)
        print(f"époque {epoch + 1} : train {tr:.4f}, test {te:.4f}, précision {100 * acc:.2f}%")

    torch.save(model.state_dict(), "mlp_mnist.pt")