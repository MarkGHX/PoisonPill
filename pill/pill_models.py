"""
Narrow pill blueprint models for PoisonPill.

Each pill model mirrors the architecture of its target model but uses only
1 neuron/channel per layer, following the pill blueprint design in Section 4.2
(Table 4 and Table 5 in the paper). The pill blueprint contains one neuron
in each linear layer or one channel in each convolutional layer, except for
the last two layers where N_i^p = N_L = number of classes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import typing


class NarrowCNN(nn.Module):
    """Narrow pill blueprint for the 4-layer CNN model (Table 4).

    Target CNN: Conv2d(1,30,3) -> Conv2d(30,50,3) -> Linear(1250,100) -> Linear(100,10)
    Pill:       Conv2d(1, 1,3) -> Conv2d( 1, 1,3) -> Linear(  25, 10)
    """

    def __init__(self):
        super(NarrowCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(25, 10),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def total_num(self):
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return total.float()


class NarrowAlexNet(nn.Module):
    """Narrow pill blueprint for the AlexNet model (Table 5).

    Target AlexNet: Conv2d(3,48,k=11) -> Conv2d(48,96) -> Conv2d(96,192) -> Conv2d(192,192)
                    -> Conv2d(192,128) -> Linear(4608,1024) -> Linear(1024,512) -> Linear(512,10)
    Pill:           Conv2d(3, 1,k=11) -> Conv2d(1,1) -> Conv2d(1,1) -> Conv2d(1,1)
                    -> Conv2d(1,1) -> Linear(36,1) -> Linear(1,10)

    Conv-to-FC expansion: 36 (6x6 spatial after conv layers on 32x32 input)
    """

    def __init__(self, dropout: float = 0.5):
        super(NarrowAlexNet, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=11, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1),
        )
        self.fc1 = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(1 * 6 * 6, 1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(1, 10),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def total_num(self):
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return total.float()


class NarrowVGG11(nn.Module):
    """Narrow pill blueprint for the VGG-11 model (Table 5 / Appendix D).

    Target VGG11: 8 conv layers (3->32->64->128->128->256->256->256->256) + Linear(4096,512) + Linear(512,10)
    Pill:         8 conv layers (3-> 1-> 1->  1->  1->  1->  1->  1->  1) + Linear(16, 1)
    """

    def __init__(self, dropout: float = 0.5):
        super(NarrowVGG11, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(1 * 4 * 4, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x

    @property
    def prunable_layer_names(self) -> typing.List[str]:
        return [name + '.weight' for name, module in self.named_modules() if
                isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear)]

    @property
    def total_num(self):
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v.data)) for v in self.parameters()]))
        return total.float()
