import torch
import torch.nn.functional as F

# --- A. Un canal, un filtre ---
def conv2d_simple(x, w):
    H, W = x.shape
    k = w.shape[0]
    out = torch.zeros(H - k + 1, W - k + 1)
    for i in range(H - k + 1):
        for j in range(W - k + 1):
            out[i, j] = (x[i:i+k, j:j+k] * w).sum()   # fenêtre * filtre, puis somme
    return out

img = torch.zeros(6, 6)
img[:, 3:] = 1.0                          # gauche noire, droite blanche
vertical = torch.tensor([[-1., 0., 1.],
                         [-1., 0., 1.],
                         [-1., 0., 1.]])
print(conv2d_simple(img, vertical))
print(conv2d_simple(img, vertical.T))     # le même filtre, tourné

# --- B. Plusieurs canaux, padding et stride ---
def conv2d(x, w, b, stride=1, padding=0):
    # x : (m, C_in, H, W)   w : (C_out, C_in, k, k)   b : (C_out,)
    x = F.pad(x, (padding, padding, padding, padding))   # gauche, droite, haut, bas
    m, _, H, W = x.shape
    C_out, _, k, _ = w.shape
    H_out = (H - k) // stride + 1
    W_out = (W - k) // stride + 1
    out = torch.zeros(m, C_out, H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            r, c = i * stride, j * stride
            window = x[:, :, r:r+k, c:c+k]               # (m, C_in, k, k)
            for f in range(C_out):
                out[:, f, i, j] = (window * w[f]).sum(dim=(1, 2, 3)) + b[f]
    return out

# --- C. Vérification contre PyTorch ---
torch.manual_seed(0)
x = torch.randn(2, 3, 32, 32)             # 2 images RGB de 32 x 32
w = torch.randn(8, 3, 3, 3)               # 8 filtres
b = torch.randn(8)
for stride, padding in [(1, 0), (1, 1), (2, 1)]:
    mine = conv2d(x, w, b, stride, padding)
    ref = F.conv2d(x, w, b, stride=stride, padding=padding)
    print(stride, padding, tuple(mine.shape), torch.allclose(mine, ref, atol=1e-5))

# --- D. Combien de paramètres ? ---
conv = torch.nn.Conv2d(3, 8, 3, padding=1)
print(sum(p.numel() for p in conv.parameters()))
print((3 * 32 * 32 + 1) * (8 * 32 * 32))  # nn.Linear avec les mêmes tailles