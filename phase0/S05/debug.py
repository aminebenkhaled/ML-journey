import torch
from torch import nn
from torch.utils.data import DataLoader
from p4_mnist import MLP, train_ds, device
 
# Le test à faire en premier : apprendre par coeur UN seul batch.
torch.manual_seed(0)
xb, yb = next(iter(DataLoader(train_ds, batch_size=64, shuffle=True)))
xb, yb = xb.to(device), yb.to(device)
model = MLP().to(device)
model.eval()                                  # pas de dropout pour ce test
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
 
for step in range(101):
    loss = loss_fn(model(xb), yb)
    opt.zero_grad()
    loss.backward()
    if step % 20 == 0:
        g = max(p.grad.abs().max().item() for p in model.parameters())
        print(f"pas {step:3d} : perte {loss.item():.4f}, plus grand gradient {g:.4f}")
    opt.step()
 