from flask import Flask, render_template, request
import os
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

# ---------------- FLASK SETUP ----------------
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- CLASSES ----------------
CLASS_NAMES = [
    "Normal Eye",
    "Diabetic Retinopathy",
    "Glaucoma (RG)"
]

# ---------------- MODEL ----------------
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 3)

model.load_state_dict(
    torch.load("models/multidisease_resnet18_v2_balanced.pth",
               map_location=device)
)

model.to(device)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- GRAD-CAM ----------------
class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.layer = layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.layer.register_forward_hook(forward_hook)
        self.layer.register_full_backward_hook(backward_hook)

    def generate(self, x, idx):
        output = self.model(x)
        self.model.zero_grad()
        output[0, idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = np.maximum(cam, 0)

        if cam.max() != 0:
            cam = cam / cam.max()

        return cam


# ---------------- EXPLANATION ----------------
def generate_explanation(cam):
    avg_activation = cam.mean()

    if avg_activation < 0.3:
        severity = "Mild"
    elif avg_activation < 0.55:
        severity = "Moderate"
    else:
        severity = "Severe"

    h, w = cam.shape

    regions = {
        "Upper-Left": cam[:h//2, :w//2].mean(),
        "Upper-Right": cam[:h//2, w//2:].mean(),
        "Lower-Left": cam[h//2:, :w//2].mean(),
        "Lower-Right": cam[h//2:, w//2:].mean(),
    }

    explanation = (
        f"Severity: {severity} (Average activation: {avg_activation:.2f})\n"
        f"Region-wise activation:\n"
        f"Upper-Left: {regions['Upper-Left']:.2f}\n"
        f"Upper-Right: {regions['Upper-Right']:.2f}\n"
        f"Lower-Left: {regions['Lower-Left']:.2f}\n"
        f"Lower-Right: {regions['Lower-Right']:.2f}\n\n"
        "The highlighted regions in the Grad-CAM heatmap indicate areas "
        "that contributed most to the model's decision. Warmer colors "
        "(red/yellow) represent higher importance."
    )

    return explanation


# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_path = None
    heatmap_path = None
    explanation = None

    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html")

        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(image_path)

        img = Image.open(image_path).convert("RGB")

        input_tensor = transform(img).unsqueeze(0).to(device)

        # ---- Prediction ----
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs, dim=1)

        idx = torch.argmax(probs).item()
        confidence = probs[0, idx].item() * 100

        result = f"{CLASS_NAMES[idx]} ({confidence:.2f}%)"

        # ---- GradCAM ----
        gradcam = GradCAM(model, model.layer4[-1])
        cam = gradcam.generate(input_tensor, idx)

        explanation = generate_explanation(cam)

        # ---- Overlay ----
        img_np = np.array(img.resize((224, 224)))
        cam_resized = cv2.resize(cam, (224, 224))

        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized),
            cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

        heatmap_path = os.path.join(OUTPUT_FOLDER, "result.png")
        Image.fromarray(overlay).save(heatmap_path)

    return render_template(
        "index.html",
        result=result,
        image=image_path,
        heatmap=heatmap_path,
        explanation=explanation
    )


# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
