from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from arcface_model import ArcFaceResNet50
import os

device = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "arcface_model_final.pth")

# Transform untuk gambar yang SUDAH di-crop wajah (dari MTCNN)
# Tidak perlu Normalize ulang jika dari MTCNN — cukup resize + ToTensor
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Baca num_classes otomatis dari checkpoint
def _load_num_classes(path):
    state = torch.load(path, map_location="cpu")
    # arc_margin.weight shape: (num_classes, 512)
    return state["arc_margin.weight"].shape[0]

NUM_CLASSES = _load_num_classes(model_path)
THRESHOLD = 0.15  # satu tempat saja

model = ArcFaceResNet50(num_classes=NUM_CLASSES, pretrained=False)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()
print(f"✅ Model loaded — {NUM_CLASSES} classes, threshold={THRESHOLD}")

def get_embedding(img: Image.Image) -> torch.Tensor:
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(img_tensor)
        if isinstance(emb, (tuple, list)):
            emb = emb[-1]
        emb = emb.squeeze(0)
        emb = F.normalize(emb, p=2, dim=0)
    return emb