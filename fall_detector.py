
import torch
import torch.nn as nn
import numpy as np

from torchvision.models import resnet18, ResNet18_Weights


# Configuration
DEVICE = torch.device("cpu")
SEQUENCE_LENGTH = 16
IMAGE_SIZE = 224

CHECKPOINT_PATH = (
    "fall_model_backup/fall_checkpoints/best_checkpoint.pt"
)


# LSTM architecture
class FallLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):

        _, (hidden, _) = self.lstm(x)

        output = self.dropout(hidden[-1])

        return self.fc(output)


# Fall detection system
class FallDetector:

    def __init__(self):

        print("Loading ResNet18...")

        self.cnn = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        self.cnn.fc = nn.Identity()
        self.cnn.to(DEVICE)
        self.cnn.eval()

        print("Loading LSTM checkpoint...")

        self.lstm = FallLSTM().to(DEVICE)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.lstm.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.lstm.eval()

        # ImageNet normalization
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        print("Fall detector loaded successfully!")

    def predict(self, sequence):

        if len(sequence) != SEQUENCE_LENGTH:
            raise ValueError(
                "Expected exactly 16 frames."
            )

        # Convert uint8 frames to float
        frames = torch.from_numpy(
            np.asarray(sequence)
        ).float() / 255.0

        # Shape: [16, 224, 224, 3]
        # Convert to: [16, 3, 224, 224]
        frames = frames.permute(0, 3, 1, 2)

        # ImageNet normalization
        frames = (
            frames - self.mean
        ) / self.std

        frames = frames.to(DEVICE)

        # Extract CNN features
        with torch.inference_mode():

            features = self.cnn(frames)

            # Shape: [1, 16, 512]
            features = features.unsqueeze(0)

            # LSTM prediction
            logits = self.lstm(features)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

        normal_probability = probabilities[0].item()
        fall_probability = probabilities[1].item()

        predicted_class = (
            "Fall"
            if fall_probability >= normal_probability
            else "Normal"
        )

        return {
            "prediction": predicted_class,
            "normal_probability": normal_probability,
            "fall_probability": fall_probability
        }
