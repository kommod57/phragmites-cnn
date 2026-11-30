# This is where the main dense net will bet

import numpy as np # type: ignore
# import pandas as pd  # type: ignore

# from PIL import Image # type: ignore

import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.utils.data # type: ignore
import torch.nn.functional as F # type: ignore

from torchvision.datasets import ImageFolder # type: ignore
import torchvision # type: ignore
from torchvision import transforms # type: ignore
from torch.utils.data import DataLoader # type: ignore
from torch.utils.data import random_split # type: ignore
import os

import warnings
warnings.filterwarnings('ignore')


def main():
    path_data = "C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification"

    device = "cpu"
    batch_size = 8
    epochs = 26

    # Define label weights based on class frequency
    def find_weights(folder):
        dirs = [
            os.path.join(path_data, folder, "0_not_phrag"),
            os.path.join(path_data, folder, "1_maybe_phrag"),
            os.path.join(path_data, folder, "2_phrag"),
        ]
        counts = [len(os.listdir(d)) for d in dirs]
        total = sum(counts)
        weights = [total / c for c in counts]
        return weights
                    
    print(find_weights('flattened_dataset'))
    #non_calc based:
    # class_weights = torch.tensor([4.0,1.5,1.0], device=device)

    #calc based:
    class_weights = torch.tensor(find_weights('flattened_dataset'), device=device)

    # Image transfors (resize to match DenseNet input)
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                            [0.229,0.224,0.225])
    ])


    #Dataset and loader
    dataset_dir = "C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification/flattened_dataset"



    ds = ImageFolder(dataset_dir, transform=transform)

    #80% train, 20% test
    train_size = int(0.8 * len(ds))
    test_size = len(ds) - train_size

    ds_train, ds_test = random_split(ds, [train_size, test_size])
    print(ds_test)
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    tloader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)

    test_image_paths = [ds.samples[i][0] for i in ds_test.indices]

    class DenseNet(nn.Module):
        def __init__(self, num_classes=1000, num_channels=6):
            super().__init__()
            preloaded = torchvision.models.densenet121(pretrained=True)
            self.features = preloaded.features
            self.features.conv0 = nn.Conv2d(num_channels, 64, 7, 2, 3)
            self.classifier = nn.Linear(1024, num_classes, bias=True)
            del preloaded
        def forward(self, x):
            features = self.features(x)
            out = F.relu(features, inplace=True)
            out = F.adaptive_avg_pool2d(out, (1, 1)).view(features.size(0), -1)
            out = self.classifier(out)
            return out

    classes = 3 #maybe_phrag, not_phrag, phrag
    model = DenseNet(num_classes=classes, num_channels=3).to(device)
    model.to(device)

    #Train the model under here
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(output, target, topk=(1,)):
        """Computes the accuracy over the k top predictions for the specified values of k"""
        with torch.no_grad():
            maxk = max(topk)
            batch_size = target.size(0)

            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))

            res = []
            for k in topk:
                correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size).item())
            return np.array(res)
        
    
    tlen = len(loader)
    for epoch in range(epochs):
        tloss = 0
        acc = np.zeros(1)
        for x, y in loader: 
            x = x.to(device)
            optimizer.zero_grad()
            output = model(x)
            # target = torch.zeros_like(output, device=device)
            # target[np.arange(x.size(0)), y] = 1
            loss = criterion(output, y)
            y= y.to(device)
            loss.backward()
            optimizer.step()

            tloss += loss.item() 
            acc += accuracy(output.cpu(), y.cpu())
            # del loss, output, y, x, target
        print('Epoch {} -> Train Loss: {:.4f}, ACC: {:.2f}%'.format(epoch+1, tloss/tlen, acc[0]/tlen))

    @torch.no_grad()
    def prediction(model, loader):
        preds = np.empty(0)
        for x, _ in loader: 
            x = x.to(device)
            output = model(x)
            idx = output.max(dim=-1)[1].cpu().numpy()
            preds = np.append(preds, idx, axis=0)
        return preds

    preds = prediction(model, tloader)
    for path, pred in zip(test_image_paths, preds):
        with open("C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification/tests.txt", "a") as file:
            file.write(f"{path} -> {pred}")

if __name__ == "__main__":
    main()