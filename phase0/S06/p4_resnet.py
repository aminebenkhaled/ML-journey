import torch
from torch import nn 
from torchvision import datasets
from p4_cnn import plain , device

class BasicBlock(nn.Module):
    def __init__(self,c_in , c_out,stride=1,residual=True):
        super().__init__()
        self.residual=residual
        self.conv1=nn.Conv2d(c_in,c_out,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.shortcut = nn.Identity()   
        if residual and (stride!=1 or c_in!=c_out):
            self.shortcut=nn.Sequential(
                nn.Conv2d(c_in,c_out,1,stride=stride,bias=False),
                nn.BatchNorm2d(c_out)
            )
    def forward(self,x): 
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))                  # F(x), pas encore de ReLU
        if self.residual:
            out = out + self.shortcut(x)                 # F(x) + x
        return self.relu(out)

class ResNet(nn.Module):
    def __init__(self, n=3, width=16, residual=True):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU())
        self.stage1 = self.make_stage(w, w, n, 1, residual)          # w x 32 x 32
        self.stage2 = self.make_stage(w, 2 * w, n, 2, residual)      # 2w x 16 x 16
        self.stage3 = self.make_stage(2 * w, 4 * w, n, 2, residual)  # 4w x 8 x 8
        self.head = nn.Linear(4 * w, 10)

    def make_stage(self, c_in, c_out, n, stride, residual):
        blocks = [BasicBlock(c_in, c_out, stride, residual)]         # réduit l'image
        for _ in range(n - 1):
            blocks.append(BasicBlock(c_out, c_out, 1, residual))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(x.mean(dim=(2, 3)))