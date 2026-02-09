import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import MultiDiseaseDataset, get_transforms
from model import get_model

CSV_PATH = "data/combined_labels_balanced.csv"
APTOS_DIR = "data/raw/aptos/train_images/train_images"
EYEPACS_DIR = "data/raw/eyepacs/train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

dataset = MultiDiseaseDataset(
    csv_file=CSV_PATH,
    aptos_dir=APTOS_DIR,
    eyepacs_dir=EYEPACS_DIR,
    transform=get_transforms()
)

loader = DataLoader(dataset, batch_size=16, shuffle=True)

model = get_model(num_classes=3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss/len(loader):.4f}")

import os
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/multidisease_resnet18_v2_balanced.pth")
print("✅ Model saved as multidisease_resnet18_v2_balanced.pth")

