import torch
from torch import nn

class MyBatchNorm2d(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(C))              # gamma : appris
        self.bias = nn.Parameter(torch.zeros(C))               # beta : appris
        self.register_buffer("running_mean", torch.zeros(C))   # sauvés, mais pas appris
        self.register_buffer("running_var", torch.ones(C))

    def forward(self, x):                                      # x : (m, C, H, W)
        if self.training:
            mean = x.mean(dim=(0, 2, 3))                       # une moyenne par canal
            var = x.var(dim=(0, 2, 3), unbiased=False)
            n = x.numel() / x.shape[1]                         # valeurs par canal
            with torch.no_grad():
                self.running_mean += self.momentum * (mean - self.running_mean)
                self.running_var += self.momentum * (var * n / (n - 1) - self.running_var)
        else:
            mean, var = self.running_mean, self.running_var
        s = (1, -1, 1, 1)                                      # (C,) -> (1, C, 1, 1)
        z = (x - mean.view(s)) / torch.sqrt(var.view(s) + self.eps)
        return self.weight.view(s) * z + self.bias.view(s)

if __name__ == "__main__":
    torch.manual_seed(0)
    mine, ref = MyBatchNorm2d(4), nn.BatchNorm2d(4)
    for _ in range(3):
        x = 5 + 3 * torch.randn(16, 4, 8, 8)
        out, out_ref = mine(x), ref(x)
    print(out.mean(dim=(0, 2, 3)).abs().max().item() < 1e-5, out.std(dim=(0, 2, 3)))
    print("train :", torch.allclose(out, out_ref, atol=1e-5))
    mine.eval(); ref.eval()
    print("eval  :", torch.allclose(mine(x), ref(x), atol=1e-5))
    print("moyenne gardée :", mine.running_mean)