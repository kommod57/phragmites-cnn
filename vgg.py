def main():
    # ==== SETTINGS ====
    epochs = 30
    batch_size = 16
    train_ratio = 0.8  # 80% train / 20% test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==== TRANSFORMS ====
    # Data augmentation only for training
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),      # flip images
        transforms.RandomRotation(degrees=15),       # small rotations
        transforms.ColorJitter(brightness=0.2,
                               contrast=0.2,
                               saturation=0.2,
                               hue=0.02),           # lighting variation
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # random shifts
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),       # zoom in/out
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
    full_dataset = datasets.ImageFolder(root="../flattened_dataset", transform=None)

    train_size = int(train_ratio * len(full_dataset))
    test_size = len(full_dataset) - train_size

    train_dataset, test_dataset = random_split(
        full_dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply transforms separately
    train_dataset.dataset.transform = train_transform
    test_dataset.dataset.transform = test_transform

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ==== MODEL ====
    model = models.vgg16(weights=None)

    state_dict = torch.load("vgg16-397923af.pth", map_location=device)
    model.load_state_dict(state_dict, strict=False)

    num_ftrs = model.classifier[6].in_features

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[6] = nn.Linear(num_ftrs, 3)
    model = model.to(device)

    # ==== LOSS & OPTIMIZER ====
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # ==== TRAINING LOOP ====
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss:.4f} | Train Acc: {train_acc:.2f}%")

    # ==== EVALUATION ====
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    test_acc = 100 * correct / total
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    # ==== SAVE MODEL ====
    torch.save(model.state_dict(), "vgg16_phragmites.pth")
    print("Model saved as vgg16_phragmites.pth")


if __name__ == "__main__":
    main()