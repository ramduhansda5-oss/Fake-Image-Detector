import torch
import torch.nn as nn
import timm
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import os

# 🔹 FOLDER PATHS (Aapke Screenshot ke hisab se)
TRAIN_DIR = "dataset/train"   # Training images yahan hain
VAL_DIR = "dataset/test"      # Testing/Validation images yahan hain

# Check agar folder exist karte hain
if not os.path.exists(TRAIN_DIR):
    print(f"Error: '{TRAIN_DIR}' folder nahi mila! Check karein ki path sahi hai.")
    exit()

# 🔹 Transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.GaussianBlur(3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# 🔹 1. Load Training Data
train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
print(f"Training Data Loaded: {len(train_dataset)} images found. Classes: {train_dataset.classes}")

# 🔹 2. Handle Class Imbalance (Real vs Fake counts)
targets = train_dataset.targets
class_counts = torch.bincount(torch.tensor(targets))

if len(class_counts) == 0:
    print("Error: Training folder khali hai!")
    exit()

weights = 1.0 / class_counts.float()
sample_weights = [weights[label] for label in targets]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)

# 🔹 3. Load Validation Data (Optional but recommended for checking accuracy)
if os.path.exists(VAL_DIR):
    val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    print(f"Validation Data Loaded: {len(val_dataset)} images.")
else:
    val_loader = None
    print("Warning: 'dataset/test' folder nahi mila, sirf training hogi.")

# 🔹 Model Setup (EfficientNet)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")

model = timm.create_model("efficientnet_b0", pretrained=True)
model.classifier = nn.Linear(model.classifier.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 🔹 Training Loop
EPOCHS = 15

# Windows ke liye ye line zaroori hai
if __name__ == '__main__':
    print("Training Started...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Training Loss: {avg_loss:.4f}")

        # (Optional) Har epoch ke baad Test folder par accuracy check karein
        if val_loader:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            acc = 100 * correct / total
            print(f"Epoch [{epoch+1}] Validation Accuracy: {acc:.2f}%")

    # Save Model
    torch.save(model.state_dict(), "best_model.pth")
    print("Training Completed! Model saved as 'best_model.pth'")

