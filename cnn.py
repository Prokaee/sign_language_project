# cnn.py

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SignLangDataset
from utils import split_dataset  # benutze deine eigene Split-Funktion
from torchsummary import summary

# --- Konfiguration ---
DATA_DIR    = "sign_lang_train"
CSV_FILE    = "labels.csv"
BATCH_SIZE  = 64
NUM_EPOCHS  = 10
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.8
SEED        = 42
NUM_CLASSES = 36
IMAGE_SIZE  = (128, 128)

# --- Daten-Transform ---
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- Dataset & Loader ---
full_dataset = SignLangDataset(
    csv_file=CSV_FILE,
    root_dir=DATA_DIR,
    transform=transform
)
# Hier verwenden wir deine utils.split_dataset
train_dataset, val_dataset = split_dataset(
    full_dataset,
    split_ratio=TRAIN_RATIO,
    shuffle=True,
    seed=SEED
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# --- Modell ---
class SignCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(SignCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1) # we can change 3. parameter, basicly gridsize of convolution
        pool_size = IMAGE_SIZE[0] // 4
        feature_dim = 64 * pool_size * pool_size
        self.fc1   = nn.Linear(feature_dim, 128)
        self.fc2   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)) 
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

if __name__ == "__main__":
    # --- Zusammenfassung ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SignCNN().to(device)
    summary(model, input_size=(1, *IMAGE_SIZE), device=str(device))

    # --- Training ---
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            imgs = batch['image'].to(device).float() / 255.0
            labels = batch['label'].to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{NUM_EPOCHS} - Loss: {avg_loss:.4f}")

    # --- Speichern ---
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/sign_cnn.pth')
