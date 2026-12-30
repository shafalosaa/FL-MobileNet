"""pytorchexample: Flower + MobileNetV2 pada PAD-UFES-20."""

import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

# ---------- Path ----------
ROOT = Path(__file__).resolve().parents[2]          # folder utama repo (fl-skin / FL-MobileNet)
# Lokasi data bisa diganti lewat variabel lingkungan PADUFES_DIR (dipakai di Kaggle)
DATA_DIR = Path(os.environ.get("PADUFES_DIR", ROOT / "data" / "PAD-UFES-20"))
BASELINE_PATH = ROOT / "models" / "mobilenet_padufes.pth"

# URUTAN KELAS HARUS SAMA saat training baseline dan FL
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Preprocessing HARUS sama untuk baseline dan FL
TRANSFORM = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


# ---------- Model ----------
def Net(num_classes=6, pretrained=False):
    w = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    m = models.mobilenet_v2(weights=w)
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    return m


def load_baseline(path=BASELINE_PATH):
    m = Net()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m


def get_weights(net):
    return [v.cpu().numpy() for _, v in net.state_dict().items()]


def set_weights(net, params):
    sd = OrderedDict(
        {k: torch.tensor(v) for k, v in zip(net.state_dict().keys(), params)}
    )
    net.load_state_dict(sd, strict=True)


# ---------- Data ----------
_IMG_INDEX = None
_META_PATH = None


def _find_img(name):
    """Cari file gambar di seluruh subfolder DATA_DIR."""
    global _IMG_INDEX
    if _IMG_INDEX is None:
        _IMG_INDEX = {
            p.name: p
            for p in DATA_DIR.rglob("*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        }
    return _IMG_INDEX[name]


def _meta_path():
    """Cari metadata.csv di DATA_DIR (di subfolder mana pun)."""
    global _META_PATH
    if _META_PATH is None:
        found = list(DATA_DIR.rglob("metadata.csv"))
        if not found:
            raise FileNotFoundError(f"metadata.csv tidak ditemukan di {DATA_DIR}")
        _META_PATH = found[0]
    return _META_PATH


class PadUfesDataset(Dataset):
    def __init__(self, df, transform=TRANSFORM):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(_find_img(row["img_id"])).convert("RGB")
        return self.transform(img), int(row["label"])


def _read_meta():
    df = pd.read_csv(_meta_path())
    df["label"] = df["diagnostic"].map(CLASS_TO_IDX)
    return df


def _split_by_patient(df, frac, seed):
    """Pisahkan df menjadi (sisa, bagian sebesar frac) berdasarkan patient_id."""
    patients = np.array(sorted(df["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = max(1, int(len(patients) * frac))
    part = df[df["patient_id"].isin(patients[:n])]
    rest = df[df["patient_id"].isin(patients[n:])]
    return rest, part


def _global_split(seed=42, test_frac=0.15):
    """Test set global dipisah dulu per pasien; sisanya dibagi ke klien."""
    df = _read_meta()
    train_pool, test_df = _split_by_patient(df, test_frac, seed)
    return train_pool, test_df


def partition_ids(df, num_partitions, seed=42):
    patients = np.array(sorted(df["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    groups = np.array_split(patients, num_partitions)
    return [df[df["patient_id"].isin(g)] for g in groups]  # IID sederhana


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    train_pool, _ = _global_split()
    part = partition_ids(train_pool, num_partitions)[partition_id]
    train_df, val_df = _split_by_patient(part, 0.2, seed=42)
    trainloader = DataLoader(PadUfesDataset(train_df), batch_size=batch_size,
                             shuffle=True, num_workers=0)
    valloader = DataLoader(PadUfesDataset(val_df), batch_size=batch_size,
                           num_workers=0)
    return trainloader, valloader


def load_centralized_dataset():
    """Test set global (pasien tidak dipakai klien mana pun)."""
    _, test_df = _global_split()
    return DataLoader(PadUfesDataset(test_df), batch_size=64, num_workers=0)


# ---------- Train & test ----------
def train(net, trainloader, epochs, lr, device):
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    return running_loss / max(1, epochs * len(trainloader))


def test(net, testloader, device):
    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    return loss / len(testloader), accuracy