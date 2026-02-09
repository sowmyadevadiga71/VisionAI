import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os

# ---------------- CONFIG ----------------
MODEL_PATH = "models/multidisease_resnet18_v2_balanced.pth"
IMAGE_PATH = r"data\raw\aptos\test_images\test_images\e7defafeb957.png"

CLASS_NAMES = ["Normal Eye", "Diabetic Retinopathy", "Glaucoma (RG)"]
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- MODEL ----------------
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- GRAD-CAM ----------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x, class_idx):
        output = self.model(x)
        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = cam.cpu().numpy()
        cam = np.maximum(cam, 0)
        cam = cam / cam.max()
        return cam

# ---------------- LOAD IMAGE ----------------
orig_img = Image.open(IMAGE_PATH).convert("RGB")
orig_resized = orig_img.resize((224, 224))   # 🔴 IMPORTANT FIX
orig_np = np.array(orig_resized)

img_tensor = transform(orig_img).unsqueeze(0).to(device)

# ---------------- PREDICTION ----------------
with torch.no_grad():
    outputs = model(img_tensor)
    probs = F.softmax(outputs, dim=1)
    pred_idx = torch.argmax(probs, dim=1).item()
    confidence = probs[0, pred_idx].item() * 100

pred_class = CLASS_NAMES[pred_idx]

print(f"Prediction: {pred_class}")
print(f"Confidence: {confidence:.2f}%")

# ---------------- GRAD-CAM ----------------
cam_generator = GradCAM(model, model.layer4[-1])
cam = cam_generator.generate(img_tensor, pred_idx)

# Resize CAM properly
cam_resized = cv2.resize(cam, (224, 224))
heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# ✅ SAME SIZE OVERLAY
overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)

# ---------------- SAVE OUTPUT ----------------
filename = f"{pred_class.replace(' ', '_')}_{confidence:.1f}.png"
out_path = os.path.join(OUTPUT_DIR, filename)
Image.fromarray(overlay).save(out_path)

print(f"Heatmap saved at: {out_path}")
