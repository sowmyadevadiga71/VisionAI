import torch
import random
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix

from dataset import MultiDiseaseDataset, get_transforms
from model import get_model

CSV_PATH = "data/combined_labels_balanced.csv"
APTOS_DIR = "data/raw/aptos/train_images/train_images"
EYEPACS_DIR = "data/raw/eyepacs/train"
MODEL_PATH = "models/multidisease_resnet18.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = MultiDiseaseDataset(
    csv_file=CSV_PATH,
    aptos_dir=APTOS_DIR,
    eyepacs_dir=EYEPACS_DIR,
    transform=get_transforms()
)

# 🔥 evaluate only 300 samples
indices = random.sample(range(len(dataset)), 300)
subset = Subset(dataset, indices)

loader = DataLoader(subset, batch_size=16, shuffle=False)

model = get_model(num_classes=3).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_preds,
    target_names=["Normal", "DR", "Glaucoma (RG)"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
