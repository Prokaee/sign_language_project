import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SignLangDataset
from utils import split_dataset
from cnn import SignCNN, IMAGE_SIZE, NUM_CLASSES

# Konfiguration
CSV_FILE = "labels.csv"
DATA_DIR = "sign_lang_train"
BATCH_SIZE = 64
SEED = 42
TRAIN_RATIO = 0.8
MODEL_PATH = "models/sign_cnn.pth"

# Device (GPU oder CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformation wie beim Training
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Dataset laden und splitten (wie beim Training)
full_dataset = SignLangDataset(csv_file=CSV_FILE, root_dir=DATA_DIR, transform=transform)
_, val_dataset = split_dataset(full_dataset, split_ratio=TRAIN_RATIO, shuffle=True, seed=SEED)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Modell instanziieren und laden
model = SignCNN(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Accuracy testen
correct = 0
total = 0

with torch.no_grad():
    for batch in val_loader:
        images = batch['image'].to(device).float() / 255.0
        labels = batch['label'].to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        print("correct =", (predicted == labels).sum().item(), "/", labels.size(0))

accuracy = correct / total * 100
print(f"Validation Accuracy: {accuracy:.2f}%")

# Welche sachen werden fehlerhaft Klassifiziert ggf zusammenhänge