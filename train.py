import time
from pathlib import Path
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torch import Generator
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))
    

class EarlyStopping:
    def __init__(self, patience=4, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
    

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':
    path = Path(__file__).resolve().parent
    data_dir = path/'data'
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    devset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)

    train_size = int(0.8 * len(devset))
    val_size = len(devset) - train_size

    trainset, valset = random_split(devset, [train_size, val_size], Generator().manual_seed(42))

    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)
    valloader = DataLoader(valset, batch_size=64, shuffle=False, num_workers=0)

    img, label = trainset[0]
    print(img.shape)
    print(label)
    print(len(trainset), len(valset))

    net = Net()
    net.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

    start = time.time()
    train_correct = 0
    train_total = 0
    max_epochs = 100
    es = EarlyStopping(min_delta=1)
    for epoch in range(max_epochs):
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        print(f'epoch: {epoch + 1:2d}, loss: {running_loss:7.2f}, acc: {train_correct * 100 / train_total:.2f}%')

        if epoch > 10:
            es(running_loss)
            if es.early_stop:
                break

        train_total = 0
        train_correct = 0
        

    train_time = time.time() - start
    mins = int(train_time / 60)
    secs = int(train_time - mins * 60)
    print(f'训练用时: {mins}分{secs}秒')
    print('correct:', train_correct)
    print('total:', train_total)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in valloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('验证集表现:')
    print('correct:', correct)
    print('total:', total)

    torch.save(net.state_dict(), path / 'model.pth')
