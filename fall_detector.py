"""Legacy full-frame ResNet18 + LSTM fall detector (kept for benchmarking).

Note: Full-frame fall prediction produced 5/5 false alarms on construction
footage. Prefer ``pose_fall_detector.PoseFallDetector`` for new runs.
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from config import DEFAULT_FALL_CHECKPOINT, SEQUENCE_LENGTH, resolve_device

IMAGE_SIZE = 224
CHECKPOINT_PATH = DEFAULT_FALL_CHECKPOINT


class FallLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        output = self.dropout(hidden[-1])
        return self.fc(output)


class FallDetector:
    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
    ):
        self.device = torch.device(resolve_device(device))
        self.checkpoint_path = Path(checkpoint_path or CHECKPOINT_PATH)

        print(f"Loading ResNet18 on {self.device}...")
        self.cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn.fc = nn.Identity()
        self.cnn.to(self.device)
        self.cnn.eval()

        print(f"Loading LSTM checkpoint: {self.checkpoint_path}...")
        self.lstm = FallLSTM().to(self.device)
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        self.lstm.load_state_dict(checkpoint["model_state_dict"])
        self.lstm.eval()

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 3, 1, 1)
        print("Fall detector loaded successfully!")

    def predict(self, sequence):
        if len(sequence) != SEQUENCE_LENGTH:
            raise ValueError(f"Expected exactly {SEQUENCE_LENGTH} frames.")

        frames = torch.from_numpy(np.asarray(sequence)).float() / 255.0
        frames = frames.permute(0, 3, 1, 2).to(self.device)
        frames = (frames - self.mean) / self.std

        with torch.inference_mode():
            features = self.cnn(frames).unsqueeze(0)
            logits = self.lstm(features)
            probabilities = torch.softmax(logits, dim=1)[0]

        normal_probability = probabilities[0].item()
        fall_probability = probabilities[1].item()
        predicted_class = (
            "Fall" if fall_probability >= normal_probability else "Normal"
        )

        return {
            "prediction": predicted_class,
            "normal_probability": normal_probability,
            "fall_probability": fall_probability,
        }
