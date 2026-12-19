"""Trains a CNN on MNIST and saves it to data/digit_reader.pt.

Run from the repo root: python -m ink_reader.reader
"""
import gzip
import os

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

FOLDER = os.path.join("data", "mnist")
SAVE_TO = os.path.join("data", "digit_reader.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_images(name):
    # MNIST image files: 16-byte header, then 1 byte per pixel
    raw = gzip.open(os.path.join(FOLDER, name)).read()
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 28, 28) / 255


def read_labels(name):
    raw = gzip.open(os.path.join(FOLDER, name)).read()
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


class Reader(nn.Module):
    """28x28 picture in, 10 scores out (one per digit)."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def prepare(ink):
    """Any drawing (0 = paper, 1 = ink) in, a 28x28 MNIST-style picture out."""
    rows, cols = np.nonzero(ink > 0.1)
    if len(rows) == 0:
        return np.zeros((28, 28))

    crop = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape
    scale = 20 / max(h, w)
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))

    img = Image.fromarray((crop * 255).astype(np.uint8))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    resized = np.array(img) / 255

    ys, xs = np.mgrid[0:new_h, 0:new_w]
    total = resized.sum()
    mid_y = (ys * resized).sum() / total
    mid_x = (xs * resized).sum() / total

    top = min(max(round(14 - mid_y), 0), 28 - new_h)
    left = min(max(round(14 - mid_x), 0), 28 - new_w)
    box = np.zeros((28, 28))
    box[top:top + new_h, left:left + new_w] = resized
    return box


def train(epochs=8, seed=0):
    torch.manual_seed(seed)
    train_x = torch.tensor(read_images("train-images-idx3-ubyte.gz"), dtype=torch.float32, device=DEVICE).unsqueeze(1)
    train_y = torch.tensor(read_labels("train-labels-idx1-ubyte.gz"), device=DEVICE)
    test_x = torch.tensor(read_images("t10k-images-idx3-ubyte.gz"), dtype=torch.float32, device=DEVICE).unsqueeze(1)
    test_y = torch.tensor(read_labels("t10k-labels-idx1-ubyte.gz"), device=DEVICE)

    reader = Reader().to(DEVICE)
    optimizer = torch.optim.Adam(reader.parameters(), lr=1e-3)
    for epoch in range(epochs):
        reader.train()
        order = torch.randperm(len(train_x), device=DEVICE)
        for start in range(0, len(train_x), 128):
            rows = order[start:start + 128]
            loss = F.cross_entropy(reader(train_x[rows]), train_y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        right = score(reader, test_x, test_y)
        print(f"pass {epoch + 1} of {epochs}: last loss {loss.item():.3f}, test {right:.4f} right")
    return reader, right


def score(reader, x, y):
    reader.eval()
    with torch.no_grad():
        guesses = torch.cat([reader(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])
    return (guesses == y).float().mean().item()


if __name__ == "__main__":
    reader, right = train()
    torch.save(reader.state_dict(), SAVE_TO)
    print(f"saved {SAVE_TO}, test {right:.4f} right")
