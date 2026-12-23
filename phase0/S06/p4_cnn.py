import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

# --- A. Les données ---
mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)   # par canal, sur l'entraînement
plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
augmented = transforms.Compose([
    transforms.RandomCrop(32, padding=4),       # décale l'image de 4 pixels au plus
    transforms.RandomHorizontalFlip(),          # miroir, une fois sur deux
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

def make_loaders(augment, batch_size=128):
    train_ds = datasets.CIFAR10("data", train=True, download=True,
                                transform=augmented if augment else plain)
    test_ds = datasets.CIFAR10("data", train=False, download=True, transform=plain)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
            DataLoader(test_ds, batch_size=1000))

# --- B. Le modèle ---
def conv_block(c_in, c_out, bn):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(c_out))
    layers.append(nn.ReLU())
    return layers

class CNN(nn.Module):
    def __init__(self, bn=True):
        super().__init__()
        self.features = nn.Sequential(                                   # 3 x 32 x 32
            *conv_block(3, 32, bn), *conv_block(32, 32, bn), nn.MaxPool2d(2),      # 32 x 16 x 16
            *conv_block(32, 64, bn), *conv_block(64, 64, bn), nn.MaxPool2d(2),     # 64 x 8 x 8
            *conv_block(64, 128, bn), *conv_block(128, 128, bn),                   # 128 x 8 x 8
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x)                    # (m, 128, 8, 8)
        x = x.mean(dim=(2, 3))                  # moyenne globale : (m, 128)
        return self.head(x)

# --- C. La boucle de S05 ---
def train_epoch(model, dl, loss_fn, opt):
    model.train()
    total, correct = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    n = len(dl.dataset)
    return total / n, correct / n

@torch.no_grad()
def evaluate(model, dl, loss_fn):
    model.eval()
    total, correct = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    n = len(dl.dataset)
    return total / n, correct / n

def run(name, bn, augment, epochs=10):
    torch.manual_seed(0)
    train_dl, test_dl = make_loaders(augment)
    model = CNN(bn).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"\n{name} : {sum(p.numel() for p in model.parameters())} paramètres")
    for epoch in range(epochs):
        t = time.perf_counter()
        tr, tr_acc = train_epoch(model, train_dl, loss_fn, opt)
        te, te_acc = evaluate(model, test_dl, loss_fn)
        print(f"époque {epoch + 1} : train {tr:.3f} ({100 * tr_acc:.1f}%), "
              f"test {te:.3f} ({100 * te_acc:.1f}%), {time.perf_counter() - t:.0f} s")

if __name__ == "__main__":
    print("device :", device)
    #run("sans BatchNorm", bn=False, augment=False)
    #run("avec BatchNorm", bn=True, augment=False)
    run("BatchNorm + augmentation", bn=True, augment=True)