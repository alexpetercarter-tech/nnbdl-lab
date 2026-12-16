"""Train the Session 2 FNN in PyTorch in its own process."""
import json, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from nnbdl_data import load_split, SEED

X_tr, X_va, X_te, y_tr, y_va, y_te = load_split()
torch.manual_seed(SEED)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(),
                      nn.Linear(128, 64), nn.ReLU(),
                      nn.Linear(64, 10))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
dl = DataLoader(TensorDataset(torch.from_numpy(X_tr),
                              torch.from_numpy(y_tr).long()),
                batch_size=256, shuffle=True,
                generator=torch.Generator().manual_seed(SEED))

@torch.no_grad()
def evaluate(X, y):
    model.eval()
    logits = model(torch.from_numpy(X))
    yt = torch.from_numpy(y).long()
    acc = (logits.argmax(1) == yt).float().mean().item()
    return loss_fn(logits, yt).item(), acc, logits

hist = {"val_loss": [], "val_accuracy": []}
best, wait, patience = float("inf"), 0, 5
t0 = time.perf_counter()
for epoch in range(50):
    model.train()
    for xb, yb in dl:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    vl, va, _ = evaluate(X_va, y_va)
    hist["val_loss"].append(vl)
    hist["val_accuracy"].append(va)
    if vl < best:                      # ModelCheckpoint
        best, wait = vl, 0
        torch.save({"epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optim_state": opt.state_dict()},
                   "../results/s4_torch_best.pt")
    else:                              # EarlyStopping
        wait += 1
        if wait >= patience:
            break
secs = time.perf_counter() - t0

ckpt = torch.load("../results/s4_torch_best.pt")
model.load_state_dict(ckpt["model_state"])
t_loss, t_acc, logits = evaluate(X_te, y_te)
np.save("../results/s4_torch_pred.npy",
        logits.argmax(1).numpy())
report = {"epochs": epoch + 1, "best_epoch": ckpt["epoch"],
          "test_loss": t_loss, "test_accuracy": t_acc,
          "train_seconds": secs, **hist}
with open("../results/s4_torch_report.json", "w") as f:
    json.dump(report, f)
print(f"PyTorch: stopped after {epoch + 1} epochs,"
      f" best epoch {ckpt['epoch']}")
print(f"         best val_loss {best:.4f}"
      f"  test accuracy {t_acc:.4f}")
