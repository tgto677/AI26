import  os
os.environ['KMP_DUPLICATE_LIB_OK'] = "TRUE"
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from train import EarlyStopping, device, set_seed
from pathlib import Path
import time
from augmentation import trainloader, valloader, testloader, testset
import matplotlib.pyplot as plt


def init_resnet(model):
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)

    for name, params in model.named_parameters():
        if name.startswith('layer1') or name.startswith('layer2'):
            params.requires_grad = False
        else:
            params.requires_grad = True

    model.to(device)


set_seed(42)

if __name__ == '__main__':
    path = Path(__file__).resolve().parent
    model = models.resnet18(weights='DEFAULT')
    init_resnet(model)
    
    n = len(testset.classes)
    print(testset.classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)

    start = time.time()
    val_correct = 0
    val_total = 0
    
    max_epochs = 100
    losses = []
    accs = []
    es = EarlyStopping(min_delta=0.01)
    for epoch in range(max_epochs):
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            for images, labels in valloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss = criterion(outputs, labels)
                running_loss += val_loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        acc = val_correct * 100 / val_total
        running_loss /= len(valloader)
        print(f'epoch: {epoch + 1:2d}, val_loss: {running_loss:7.4f}, val_acc: {acc:.2f}%')
        losses.append(running_loss)
        accs.append(acc)

        if epoch > 10:
            es(running_loss)
            if es.early_stop:
                break

        val_total = 0
        val_correct = 0
        
    x = list(range(len(losses)))
    plt.plot(x, losses)
    plt.plot(x, accs)
    plt.savefig('figure_resnet.png')
    plt.close()

    train_time = time.time() - start
    mins = int(train_time / 60)
    secs = int(train_time - mins * 60)
    print(f'训练用时: {mins}分{secs}秒')
    print('验证集表现:')
    print('correct:', val_correct)
    print('total:', val_total)

    correct = [0] * n
    total = [0] * n
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            for i in range(len(labels)):
                true_label = labels[i].item()
                total[true_label] += 1
                if predicted[i] == labels[i]:
                    correct[true_label] += 1

    print('测试集表现:')
    for i in range(n):
        print(f'class: {testset.classes[i]:11s}, total: {total[i]:4d}, correct: {correct[i]:4d}, acc: {correct[i] * 100 / total[i]:5.2f}%')

    torch.save(model.state_dict(), path / 'my_resnet18.pth')
