"""Fine-tunes the fall LSTM with normal construction clips. Run on a Colab GPU."""
import copy
import io
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

DATA = "fall_retrain"
OLD = f"{DATA}/best_checkpoint.pt"
NEW = f"{DATA}/best_checkpoint_v2.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
cnn.fc = nn.Identity()
cnn.to(device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


@torch.inference_mode()
def features(seq):
    x = torch.from_numpy(seq).to(device).permute(0, 3, 1, 2).float() / 255
    return cnn((x - mean) / std).cpu()


def urfd(split):
    """Reads the saved 16-frame sequences straight from the zip."""
    X, y = [], []
    with zipfile.ZipFile(f"{DATA}/fall_{split}.zip") as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".npy"):
                continue
            label = name.replace("\\", "/").split("/")[-2].lower()
            assert label in ("fall", "normal"), name
            X.append(features(np.load(io.BytesIO(z.read(name)))))
            y.append(int(label == "fall"))
    print(split, "URFD sequences:", len(y), "falls:", sum(y))
    return X, y


def video_windows(path):
    cap = cv2.VideoCapture(path)
    buffer, out, n = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
        buffer = (buffer + [rgb])[-16:]
        if len(buffer) == 16 and (n - 16) % 8 == 0:
            out.append(features(np.stack(buffer)))
    assert out, f"No windows read from {path}"
    return out


class FallLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(512, 128, 1, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.fc(self.dropout(hidden[-1]))


train_X, train_y = urfd("train")
val_X, val_y = urfd("val")
test_X, test_y = urfd("test")

clips = f"{DATA}/clips"
for name in [f"train_{i:02d}" for i in range(1, 7)]:
    w = video_windows(f"{clips}/{name}.mp4")
    train_X += w
    train_y += [0] * len(w)
w = video_windows(f"{clips}/val_01.mp4")
val_X += w
val_y += [0] * len(w)

normal_tests = {
    "test_01 (unseen clip)": video_windows(f"{clips}/test_01.mp4"),
    "construction_test": video_windows(f"{DATA}/construction_test.mp4"),
}

Xtr, ytr = torch.stack(train_X), torch.tensor(train_y)
Xva, yva = torch.stack(val_X).to(device), torch.tensor(val_y).to(device)


@torch.inference_mode()
def evaluate(model, tag):
    model.eval()
    rows = []
    p = model(torch.stack(test_X).to(device)).softmax(1)[:, 1].cpu()
    truth = torch.tensor(test_y).bool()
    for t in (0.5, 0.9):
        rows.append([tag, f"URFD falls caught @{t}", int((p[truth] >= t).sum()), int(truth.sum())])
        rows.append([tag, f"URFD false alarms @{t}", int((p[~truth] >= t).sum()), int((~truth).sum())])
    for name, w in normal_tests.items():
        p = model(torch.stack(w).to(device)).softmax(1)[:, 1].cpu()
        rows.append([tag, f"{name} false windows @0.9", int((p >= 0.9).sum()), len(p)])
    return rows


model = FallLSTM().to(device)
state = torch.load(OLD, map_location=device, weights_only=True)["model_state_dict"]
model.load_state_dict(state)
results = evaluate(model, "before")

counts = torch.bincount(ytr, minlength=2).float()
loss_fn = nn.CrossEntropyLoss(weight=(len(ytr) / (2 * counts)).to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
best_loss, best_state = float("inf"), None

for epoch in range(1, 16):
    model.train()
    for idx in torch.randperm(len(ytr)).split(32):
        optimizer.zero_grad()
        loss = loss_fn(model(Xtr[idx].to(device)), ytr[idx].to(device))
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        val_loss = loss_fn(model(Xva), yva).item()
    print(f"epoch {epoch}: val loss {val_loss:.4f}")
    if val_loss < best_loss:
        best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
torch.save({"model_state_dict": best_state}, NEW)
results += evaluate(model, "after")

table = pd.DataFrame(results, columns=["model", "measure", "count", "out_of"])
table.to_csv(f"{DATA}/retrain_results.csv", index=False)
print(table.to_string(index=False))
