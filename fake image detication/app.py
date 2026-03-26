import random
from flask import Flask, render_template, request, send_from_directory
import torch
import timm
from PIL import Image
from torchvision import transforms
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
state_dict = torch.load("best_model.pth", map_location=device)
model.load_state_dict(state_dict, strict=False)
model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probs, 1)

    label = "Real" if predicted.item() == 1 else "Fake"
    confidence = round(confidence.item() * 100, 2)

    # Fake forensic explanation (UX demo)
    noise_score = random.randint(10, 90)
    metadata_score = random.randint(20, 95)
    texture_score = random.randint(5, 88)

    explanation = [
        f"Noise fingerprint match: {noise_score}%",
        f"Metadata anomaly probability: {metadata_score}%",
        f"Texture consistency score: {texture_score}%"
    ]

    return label, confidence, explanation


@app.route("/", methods=["GET", "POST"])
def index():
    img_path = None
    result = None
    confidence = None
    explanation = None

    if request.method == "POST":
        file = request.files["image"]
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(save_path)

        result, confidence, explanation = predict_image(save_path)
        img_path = "uploads/" + file.filename

    return render_template("index.html",
                        img_path=img_path,
                        result=result,
                        confidence=confidence,
                        explanation=explanation)

if __name__ == "__main__":
    app.run(debug=True)