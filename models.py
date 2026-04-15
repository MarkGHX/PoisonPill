"""
Model architectures for PoisonPill experiments.

Includes the target models used in the paper's evaluation (Section 5.1):
- CNN:     4-layer CNN for FashionMNIST / MNIST (Table 4)
- AlexNet: Simplified AlexNet for CIFAR-10
- VGG11:   VGG-11 variant for CIFAR-10 (Appendix S, Table 14)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import typing


class CNN(nn.Module):
    """4-layer CNN for FashionMNIST / MNIST (Table 4).

    Architecture: Conv2d(1,30,3) -> Conv2d(30,50,3) -> Linear(1250,100) -> Linear(100,10)
    Each conv block includes ReLU and MaxPool2d(2,2).
    """

    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 30, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(30, 50, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(1250, 100),
            nn.ReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Linear(100, 10),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = F.log_softmax(x, dim=0)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def sparsity(self):
        unpruned = torch.sum(torch.tensor([torch.sum(torch.where(v.data != 0.0, 1, 0)) for v in self.parameters()]))
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return 1 - unpruned.float() / total.float()

    @property
    def total_num(self):
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return total.float()


class AlexNet(nn.Module):
    """Simplified AlexNet for CIFAR-10 (Table 5).

    Uses conv1/conv2/fc1/fc2 block naming to be compatible with the pill
    construction pipeline. Channels: 3->48->96->192->192->128.
    Spatial output after conv2: 6x6 -> fc1 input = 128*6*6 = 4608.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=11, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
        )
        self.fc1 = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = F.log_softmax(x, dim=0)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def sparsity(self):
        unpruned = torch.sum(torch.tensor([torch.sum(torch.where(v.data != 0.0, 1, 0)) for v in self.parameters()]))
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return 1 - unpruned.float() / total.float()

    @property
    def total_num(self):
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return total.float()


class VGG11(nn.Module):
    """VGG-11 variant for CIFAR-10 (Appendix S, Table 14).

    A simplified VGG-11 with 8 conv layers (grouped into conv1 and conv2)
    followed by a single hidden FC layer and output layer.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = F.log_softmax(x, dim=0)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def sparsity(self):
        unpruned = torch.sum(torch.tensor([torch.sum(torch.where(v.data != 0.0, 1, 0)) for v in self.parameters()]))
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return 1 - unpruned.float() / total.float()
