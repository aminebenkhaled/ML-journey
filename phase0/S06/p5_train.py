import argparse
import time
import torch
from torch import nn
import wandb
from p4_cnn import device, make_loaders, evaluate
from p4_resnet import ResNet

def get_config():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="resnet20-w32")
    p.add_argument("--n", type=int, default=3)              # 6n + 2 couches
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.1)         # le maximum atteint
    p.add_argument("--wd", type=float, default=5e-4)        # la L2 de S03
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    return p.parse_args()

def train_epoch(model, dl, loss_fn, opt, sched):
    model.train()
    total, correct = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()                                        # le lr change à chaque pas
        total += loss.item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    n = len(dl.dataset)
    return total / n, correct / n

def main():
    cfg = get_config()
    torch.manual_seed(cfg.seed)
    train_dl, test_dl = make_loaders(augment=not cfg.no_augment)
    model = ResNet(cfg.n, cfg.width, residual=not cfg.no_residual).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                          nesterov=True, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(train_dl))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device : {device}, paramètres : {n_params}")
    wandb.init(project="s06-cifar10", name=cfg.name, config=vars(cfg))
    for epoch in range(1, cfg.epochs + 1):
        t = time.perf_counter()
        lr = sched.get_last_lr()[0]                         # lr au début de l'époque
        tr, tr_acc = train_epoch(model, train_dl, loss_fn, opt, sched)
        te, te_acc = evaluate(model, test_dl, loss_fn)
        dt = time.perf_counter() - t
        wandb.log({"epoch": epoch, "lr": lr, "train/loss": tr, "train/acc": tr_acc,
                   "test/loss": te, "test/acc": te_acc, "seconds": dt})
        print(f"époque {epoch:2d} : lr {lr:.4f}, train {tr:.3f} ({100 * tr_acc:.1f}%), "
              f"test {te:.3f} ({100 * te_acc:.2f}%), {dt:.0f} s")
    torch.save(model.state_dict(), f"{cfg.name}.pt")
    wandb.finish()

if __name__ == "__main__":
    main()