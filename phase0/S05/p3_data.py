import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# --- A. Un Dataset écrit soi-même ---
class Carres(Dataset):
    def __init__(self, n):
        self.x = torch.arange(n, dtype=torch.float32)
        self.y = self.x ** 2

    def __len__(self):                    # combien d'exemples ?
        return len(self.x)

    def __getitem__(self, i):             # donne-moi l'exemple i
        return self.x[i], self.y[i]

ds = Carres(10)
print(len(ds), ds[3])

torch.manual_seed(0)
for xb, yb in DataLoader(ds, batch_size=4, shuffle=True):
    print(xb, yb)

# --- B. MNIST ---
tf = transforms.Compose([
    transforms.ToTensor(),                         # image -> tenseur (1, 28, 28), valeurs dans [0, 1]
    transforms.Normalize((0.1307,), (0.3081,)),    # (x - moyenne) / écart-type
])
train_ds = datasets.MNIST("data", train=True, download=True, transform=tf)
test_ds = datasets.MNIST("data", train=False, download=True, transform=tf)
print(len(train_ds), len(test_ds))

img, label = train_ds[0]
print(img.shape, label, img.min().item(), img.max().item())

# d'où viennent 0.1307 et 0.3081
pixels = train_ds.data.float() / 255
print(pixels.mean().item(), pixels.std().item())

# --- C. Les mini-batchs ---
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=1000, shuffle=False)
xb, yb = next(iter(train_dl))
print(xb.shape, yb.shape, yb.dtype)
print(xb.flatten(1).shape)                         # une ligne par image
print(len(train_dl), len(test_dl))

# --- D. Regarder les données ---
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for ax, im, lab in zip(axes.flat, xb, yb):
    ax.imshow(im.squeeze(0), cmap="gray")
    ax.set_title(lab.item())
    ax.axis("off")
plt.savefig("s05_mnist.png")