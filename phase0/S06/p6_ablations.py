import csv
import sys
import torch
from torch import nn
from p4_cnn import device, make_loaders, evaluate
from p4_resnet import ResNet
from p5_train import train_epoch

EPOCHS, WIDTH = 10, 16

# La référence, puis une seule chose changée à chaque fois
BASE = {"n": 3, "residual": True, "augment": True, "wd": 5e-4, "seed": 0}
VARIANTS = {
    "base": {},
    "graine1": {"seed": 1},                     # mesure le hasard
    "sans_residuel": {"residual": False},
    "sans_augmentation": {"augment": False},
    "sans_wd": {"wd": 0.0},
    "56_couches": {"n": 9},
    "56_sans_residuel": {"n": 9, "residual": False},   # à comparer à 56_couches
}

def train(cfg):
    torch.manual_seed(cfg["seed"])
    train_dl, test_dl = make_loaders(cfg["augment"])
    model = ResNet(cfg["n"], WIDTH, cfg["residual"]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          nesterov=True, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.1, total_steps=EPOCHS * len(train_dl))
    for epoch in range(1, EPOCHS + 1):
        _, tr_acc = train_epoch(model, train_dl, loss_fn, opt, sched)
        _, te_acc = evaluate(model, test_dl, loss_fn)
        print(f"  époque {epoch:2d} : train {100 * tr_acc:.1f}%, test {100 * te_acc:.1f}%")
    return 100 * tr_acc, 100 * te_acc           # la dernière époque

if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)      # sans argument : toutes les variantes
    results = []
    for name in names:
        print(name)
        tr, te = train({**BASE, **VARIANTS[name]})
        results.append((name, tr, te))
        with open("ablations.csv", "a", newline="") as f:      # sauvé après chaque run
            csv.writer(f).writerow([name, f"{tr:.2f}", f"{te:.2f}"])

    print(f"\n{'variante':<20}{'train':>8}{'test':>8}{'écart':>8}")
    for name, tr, te in results:
        print(f"{name:<20}{tr:>8.1f}{te:>8.1f}{tr - te:>8.1f}")