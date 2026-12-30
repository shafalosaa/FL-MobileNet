"""Latih baseline terpusat MobileNetV2 pada PAD-UFES-20."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from torchvision.transforms import (ColorJitter, Compose, Normalize, RandomHorizontalFlip,
                                    RandomRotation, RandomVerticalFlip, Resize, ToTensor)

from pytorchexample.task import (BASELINE_PATH, CLASSES, PadUfesDataset, Net,
                                 _global_split, _split_by_patient)

EPOCHS, BATCH, LR, UNFREEZE_AT = 30, 32, 1e-4, 5
torch.manual_seed(0)
np.random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

train_tf = Compose([
    Resize((224, 224)), RandomHorizontalFlip(), RandomVerticalFlip(),
    RandomRotation(20), ColorJitter(0.2, 0.2, 0.2),
    ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

train_pool, test_df = _global_split()
train_df, val_df = _split_by_patient(train_pool, 0.15, seed=1)
print(len(train_df), "train |", len(val_df), "val |", len(test_df), "test")

nw = 2 if device == "cuda" else 0
train_loader = DataLoader(PadUfesDataset(train_df, train_tf), batch_size=BATCH,
                          shuffle=True, num_workers=nw)
val_loader = DataLoader(PadUfesDataset(val_df), batch_size=64, num_workers=nw)
test_loader = DataLoader(PadUfesDataset(test_df), batch_size=64, num_workers=nw)

counts = np.bincount(train_df["label"], minlength=len(CLASSES)).astype(float)
weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)),
                       dtype=torch.float32).to(device)

net = Net(pretrained=True).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

for p in net.features.parameters():      # awal: hanya classifier yang dilatih
    p.requires_grad = False


def predict(loader):
    net.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += net(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    return ys, ps


best = 0.0
BASELINE_PATH.parent.mkdir(exist_ok=True)
for ep in range(EPOCHS):
    if ep == UNFREEZE_AT:
        for p in net.features.parameters():
            p.requires_grad = True
    net.train()
    total = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = criterion(net(x), y)
        loss.backward()
        opt.step()
        total += loss.item()
    sched.step()
    ys, ps = predict(val_loader)
    f1 = f1_score(ys, ps, average="macro")
    bacc = balanced_accuracy_score(ys, ps)
    print(f"epoch {ep+1}/{EPOCHS} loss {total/len(train_loader):.3f} "
          f"val_macroF1 {f1:.3f} val_bacc {bacc:.3f}")
    if f1 > best:
        best = f1
        torch.save(net.state_dict(), BASELINE_PATH)

net.load_state_dict(torch.load(BASELINE_PATH, map_location=device))
ys, ps = predict(test_loader)
print("TEST accuracy:", np.mean(np.array(ys) == np.array(ps)))
print("TEST macro-F1:", f1_score(ys, ps, average="macro"))
print(classification_report(ys, ps, target_names=CLASSES, zero_division=0))