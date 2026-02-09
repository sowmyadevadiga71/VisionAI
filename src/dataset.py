import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class MultiDiseaseDataset(Dataset):
    def __init__(self, csv_file, aptos_dir, eyepacs_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.aptos_dir = aptos_dir
        self.eyepacs_dir = eyepacs_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["image"]
        label = int(row["label"])

        if label in [0, 1]:  # APTOS
            img_path = os.path.join(self.aptos_dir, img_name + ".png")
        else:  # Glaucoma (EyePACS)
            img_path = os.path.join(self.eyepacs_dir, img_name + ".jpg")

        if not os.path.exists(img_path):
            raise FileNotFoundError(img_path)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
