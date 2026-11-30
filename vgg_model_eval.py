import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "../flattened_dataset"      # same path as training (relative to where you run the script)
MODEL_PATH = "vgg16_phragmites.pth"
TRAIN_RATIO = 0.8
SEED = 42
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Same dataset + same split as training
full_dataset = datasets.ImageFolder(DATA_DIR, transform=test_transform)
train_size = int(TRAIN_RATIO * len(full_dataset))
test_size = len(full_dataset) - train_size
_, test_dataset = random_split(
    full_dataset, [train_size, test_size],
    generator=torch.Generator().manual_seed(SEED),
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Classes:", full_dataset.class_to_idx)
print(f"Evaluating on {len(test_dataset)} held-out images")

# Model (same architecture as training)
model = models.vgg16(weights=None)
model.classifier[6] = nn.Linear(4096, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs.to(DEVICE))
        all_preds.extend(outputs.argmax(1).cpu().tolist())
        all_labels.extend(labels.tolist())

acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
print(f"Test accuracy: {acc:.4f}")
print(confusion_matrix(all_labels, all_preds))
print(classification_report(all_labels, all_preds, target_names=full_dataset.classes))
