import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import os

from model import get_model

# ---------------- CONFIG ----------------
MODEL_PATH = "models/multidisease_resnet18_v2_balanced.pth"
IMAGE_PATH = r"data/raw/aptos/test_images/test_images/e4dcca36ceb4.png"
OUTPUT_PATH = "gradcam_output.png"

CLASS_NAMES = {
    0: "Normal Eye",
    1: "Diabetic Retinopathy (DR)",
    2: "Glaucoma (RG)"
}

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
model = get_model(num_classes=3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Target layer: LAST convolution layer of ResNet18
target_layer = model.layer4[-1]

# ---------------- HOOKS ----------------
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# ---------------- IMAGE TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD IMAGE ----------------
original_image = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(original_image).unsqueeze(0).to(device)

# ---------------- FORWARD + BACKWARD ----------------
output = model(input_tensor)
pred_class = torch.argmax(output, dim=1).item()

model.zero_grad()
output[0, pred_class].backward()

# ---------------- BUILD GRAD-CAM ----------------
weights = gradients.mean(dim=(2, 3), keepdim=True)
cam = (weights * activations).sum(dim=1)
cam = cam.squeeze().detach().cpu().numpy()

cam = np.maximum(cam, 0)
cam = cam / cam.max()

# Resize CAM to original image size
cam = cv2.resize(cam, original_image.size)

# Convert to heatmap
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# Overlay heatmap on image
original_np = np.array(original_image)
overlay = np.uint8(0.6 * original_np + 0.4 * heatmap)

# Save output
cv2.imwrite(OUTPUT_PATH, overlay)

print("Prediction:", CLASS_NAMES[pred_class])
print("Grad-CAM saved at:", OUTPUT_PATH)
