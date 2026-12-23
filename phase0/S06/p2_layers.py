import math
import time
import torch
from torch import nn
import torch.nn.functional as F
from p1_conv import conv2d                # la version avec boucles

# --- A. unfold : ranger les fenêtres en colonnes ---
x = torch.arange(16.).view(1, 1, 4, 4)
print(x[0, 0])
patches = F.unfold(x, kernel_size=3)      # (m, C_in*k*k, nombre de fenêtres)
print(patches.shape)
print(patches[0, :, 0])                   # la première fenêtre, aplatie

# --- B. La convolution devient un produit de matrices ---
class MyConv2d(nn.Module):
    def __init__(self, c_in, c_out, k, stride=1, padding=0):
        super().__init__()
        self.k, self.stride, self.padding = k, stride, padding
        fan_in = c_in * k * k             # entrées vues par un neurone
        self.weight = nn.Parameter(torch.randn(c_out, c_in, k, k) * math.sqrt(2 / fan_in))  # He
        self.bias = nn.Parameter(torch.zeros(c_out))

    def forward(self, x):
        m, _, H, W = x.shape
        H_out = (H + 2 * self.padding - self.k) // self.stride + 1
        W_out = (W + 2 * self.padding - self.k) // self.stride + 1
        p = F.unfold(x, self.k, padding=self.padding, stride=self.stride)  # (m, C_in*k*k, L)
        out = self.weight.flatten(1) @ p                                   # (m, C_out, L)
        return out.view(m, -1, H_out, W_out) + self.bias.view(1, -1, 1, 1)

torch.manual_seed(0)
x = torch.randn(16, 3, 32, 32)
conv = MyConv2d(3, 8, 3, stride=2, padding=1)
ref = nn.Conv2d(3, 8, 3, stride=2, padding=1)
ref.load_state_dict(conv.state_dict())    # mêmes poids
out, out_ref = conv(x), ref(x)
(out ** 2).mean().backward()
(out_ref ** 2).mean().backward()
print(torch.allclose(out, out_ref, atol=1e-5),
      torch.allclose(conv.weight.grad, ref.weight.grad, atol=1e-5))

with torch.no_grad():
    for name, f in [("boucles", lambda: conv2d(x, conv.weight, conv.bias, 2, 1)),
                    ("unfold", lambda: conv(x)),
                    ("nn.Conv2d", lambda: ref(x))]:
        t = time.perf_counter()
        f()
        print(f"{name} : {1000 * (time.perf_counter() - t):.2f} ms")

# --- C. Max pooling ---
class MyMaxPool2d(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        m, C, H, W = x.shape
        k = self.k
        x = x[:, :, :H // k * k, :W // k * k]              # enlève ce qui dépasse
        return x.view(m, C, H // k, k, W // k, k).amax(dim=(3, 5))

z = torch.tensor([[1., 3., 2., 0.],
                  [4., 2., 1., 1.],
                  [0., 1., 5., 6.],
                  [2., 0., 7., 8.]]).view(1, 1, 4, 4).requires_grad_()
y = MyMaxPool2d(2)(z)
print(y[0, 0])
y.sum().backward()
print(z.grad[0, 0])                       # qui reçoit le gradient ?
print(torch.equal(MyMaxPool2d(2)(x), nn.MaxPool2d(2)(x)))

# --- D. Champ réceptif, mesuré avec l'autograd ---
def receptive_field(net, size=65):
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    y = net(x)
    c = y.shape[2] // 2
    y[0, 0, c, c].backward()              # un seul neurone de sortie, au centre
    rows = (x.grad[0, 0] != 0).any(dim=1) # les lignes de l'image qui l'influencent
    return rows.sum().item()

def make(*strides):                       # convs 3x3, tous les poids à 1
    layers = []
    for s in strides:
        c = nn.Conv2d(1, 1, 3, stride=s, padding=1)
        nn.init.ones_(c.weight)
        layers.append(c)
    return nn.Sequential(*layers)

print(receptive_field(make(1)), receptive_field(make(1, 1)), receptive_field(make(1, 1, 1)))
print(receptive_field(make(2, 1, 1)), receptive_field(make(2, 2, 2)))