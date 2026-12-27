import torch.nn as nn

class DrivingCNN(nn.Module):
    """Small CNN: RGB image -> normalized steering and throttle."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 48, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 2 * 4, 100), nn.ReLU(),
            nn.Linear(100, 2), nn.Tanh()
        )

    def forward(self, x):
        return self.head(self.features(x))


class StopSignCNN(nn.Module):
    """Small CNN: RGB image -> probability of a visible stop sign."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 48, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 2 * 4, 100), nn.ReLU(),
            nn.Linear(100, 1),
        )

    def forward(self, x):
        return self.head(self.features(x))
