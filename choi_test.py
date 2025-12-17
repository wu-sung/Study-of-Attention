import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"


# SE Block
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        z = F.adaptive_avg_pool2d(x, 1).view(b, c)
        s = F.relu(self.fc1(z))
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s, s


# Residual Block
class ResBlock(nn.Module):
    def __init__(self, channels, use_se=False):
        super().__init__()
        self.use_se = use_se

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

        if use_se:
            self.se = SEBlock(channels)

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.use_se:
            out, s = self.se(out)
        else:
            s = None

        out = F.relu(out + identity)
        return out, s


# Mini ResNet
class ResNetMini(nn.Module):
    def __init__(self, use_se=False):
        super().__init__()

        self.stem = nn.Conv2d(3, 64, 3, padding=1)
        self.block1 = ResBlock(64, use_se)
        self.block2 = ResBlock(64, use_se)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = F.relu(self.stem(x))
        x, _ = self.block1(x)
        x, s = self.block2(x)

        feat = x
        x = self.pool(x).view(x.size(0), -1)
        out = self.fc(x)

        return out, feat, s


# ===============================
# Dataset
# ===============================
transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
testset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True
)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=128, shuffle=False
)

# Train function
def train(model, epochs=10):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        loss_sum = 0
        for imgs, labels in trainloader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            out, _, _ = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {loss_sum:.3f}")


# ===============================
# Train models
# ===============================
print("Training CNN (No SE)")
model_plain = ResNetMini(use_se=False)
train(model_plain, epochs=10)

print("\nTraining CNN + SE")
model_se = ResNetMini(use_se=True)
train(model_se, epochs=10)

# Feature extraction
model_plain.eval()
model_se.eval()

imgs, _ = next(iter(testloader))
imgs = imgs.to(device)

with torch.no_grad():
    _, feat_plain, _ = model_plain(imgs)
    _, feat_se, s = model_se(imgs)

mean_plain = feat_plain.mean(dim=(0, 2, 3)).cpu().numpy()
mean_se = feat_se.mean(dim=(0, 2, 3)).cpu().numpy()
s_mean = s.mean(dim=0).view(-1).cpu().numpy()

# Configure all things
plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.title("CNN (Trained, No SE)")
plt.plot(mean_plain)
plt.xlabel("Channel Index")
plt.ylabel("Mean Activation")

plt.subplot(1, 3, 2)
plt.title("CNN + SE (Trained Feature)")
plt.plot(mean_se)
plt.xlabel("Channel Index")

plt.subplot(1, 3, 3)
plt.title("SE Channel Weights (s)")
plt.plot(s_mean)
plt.ylim(0, 1)
plt.xlabel("Channel Index")

plt.tight_layout()
plt.show()
