import os
import math
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')

def main():
    # ==== SETTINGS ====
    epochs = 30
    batch_size = 16
    train_ratio = 0.8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==== TRANSFORMS ====
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # ==== DATASET ====
    root = "flattened_dataset"
    train_full = datasets.ImageFolder(root, transform=train_transform)
    test_full = datasets.ImageFolder(root, transform=test_transform)

    train_size = int(train_ratio * len(train_full))
    test_size = len(train_full) - train_size
    idx_train, idx_test = random_split(
        range(len(train_full)), [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    train_dataset = torch.utils.data.Subset(train_full, idx_train.indices)
    test_dataset = torch.utils.data.Subset(test_full, idx_test.indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    train_full = datasets.ImageFolder(root, transform=train_transform)
    test_full = datasets.ImageFolder(root, transform=test_transform)
    idx_train, idx_test = random_split(range(len(train_full)), [train_size, test_size], generator=torch.Generator().manual_seed(42))
    train_dataset = torch.utils.data.Subset(train_full, idx_train.indices)
    test_dataset = torch.utils.data.Subset(test_full, idx_test.indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ==== MODEL ====
    model = models.vgg16(weights=None)
    state_dict = torch.load("vgg16-397923af.pth", map_location=device)
    model.load_state_dict(state_dict, strict=False)

    num_ftrs = model.classifier[6].in_features
    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[6] = nn.Linear(num_ftrs, 1)
    model = model.to(device)

    # ==== LOSS & OPTIMIZER ====
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # ==== TRAINING LOOP ====
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} | Train MSE: {avg_loss:.4f}")

    # ==== EVALUATION ====
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    mse = total_loss / len(test_loader)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(all_labels, all_preds)
    print(f"Test MSE: {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")

    # ==== SAVE MODEL ====
    torch.save(model.state_dict(), "vgg16_phragmites_regression.pth")
    print("Model saved as vgg16_phragmites_regression.pth")

if __name__ == "__main__":
    main()