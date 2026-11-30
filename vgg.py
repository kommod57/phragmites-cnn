import torch #type: ignore
import torch.nn as nn #type: ignore
from torchvision import datasets, transforms #type: ignore
from torch.utils.data import DataLoader #type: ignore
import torch.optim as optim #type: ignore

epochs = 10

model = torch.hub.load('pytorch/vision:v0.10.0', 'vgg16', pretrained=True)

model.classifier[6] = nn.Linear(in_features=4096,out_features=3)

model.eval()

transform = transforms.Compose([
    transforms.CenterCrop(224), #match VGG16 input
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229, 0.224, 0.225]),
])
train_dataset = datasets.ImageFolder(root='flattened_dataset',transform=transform)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.0001)



for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        i, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    print(f"Epoch {epoch+1}: Loss={running_loss:.4f}, Accuracy={100*correct/total:.2f}%")


##need to make test_loader!
#test_loader = 

# #Evaluation
# model.eval()
# correct = 0
# total = 0
# with torch.no_grad():
#     for inputs, labels in test_loader:
