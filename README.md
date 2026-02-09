# 👁️ VisionAI — Multi-Disease Eye Detection

VisionAI is a deep learning–based web application that detects multiple eye diseases from retinal images using AI. The system analyzes fundus images and predicts whether the eye is:

- ✅ Normal
- ⚠️ Diabetic Retinopathy (DR)
- ⚠️ Glaucoma (RG)

The application also provides **Grad-CAM heatmaps** to visually explain which regions influenced the AI model’s decision.

---

## 🚀 Features

- Multi-disease retina detection
- Deep learning model using ResNet18
- Grad-CAM heatmap visualization
- AI explanation of affected regions
- User-friendly web interface
- Confidence score prediction
- Upload and analyze retina images instantly

---

## 🧠 Model Details

- Architecture: ResNet18
- Framework: PyTorch
- Training: Balanced multi-dataset training
- Input size: 224 × 224 retina images
- Output classes:
  - Normal Eye
  - Diabetic Retinopathy
  - Glaucoma

---

## 🖥️ Web Application

The web interface allows users to:

1. Upload retina image
2. Run AI prediction
3. View heatmap visualization
4. Read explanation of prediction

---

## 📂 Project Structure

```
VisionAI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── train.py
│   ├── dataset.py
│   ├── model.py
│   ├── evaluate.py
│   └── gradcam.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── logo.png
│   ├── style.css
│   ├── uploads/
│   └── outputs/
│
└── data/
    └── combined_labels_balanced.csv
```


---

## ⚙️ Installation

### 1. Clone repository
```bash
git clone https://github.com/your-username/VisionAI.git
cd VisionAI
```

## 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Run application
```bash
python app.py
```

Open browser:
```bash
http://127.0.0.1:5000
```
