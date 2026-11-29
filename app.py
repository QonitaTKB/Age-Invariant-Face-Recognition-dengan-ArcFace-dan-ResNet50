from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn.functional as F
from torchvision import transforms
from inference import get_embedding, THRESHOLD   # import threshold dari satu tempat
from facenet_pytorch import MTCNN

app = Flask(__name__)
CORS(app)

device = torch.device("cpu")

# MTCNN: post_process=False agar output tensor tidak di-normalize
# sehingga tidak terjadi double normalization saat get_embedding()
mtcnn = MTCNN(image_size=112, post_process=False, device=device)

@app.route('/')
def home():
    return send_file("index.html")

@app.route('/script.js')
def serve_js():
    return send_file("script.js")

@app.route('/style.css')
def serve_css():
    return send_file("style.css")

@app.route('/verify', methods=['POST'])
def verify():
    print("MASUK VERIFY ROUTE")

    # Validasi file ada
    if 'image1' not in request.files or 'image2' not in request.files:
        return jsonify({"error": "Dua file gambar diperlukan (image1 dan image2)"}), 400

    try:
        img1 = Image.open(request.files['image1']).convert("RGB")
        img2 = Image.open(request.files['image2']).convert("RGB")
    except UnidentifiedImageError:
        return jsonify({"error": "File yang diupload bukan gambar yang valid"}), 400

    # Face detection
    face1 = mtcnn(img1)
    face2 = mtcnn(img2)

    if face1 is None and face2 is None:
        return jsonify({"error": "Wajah tidak terdeteksi pada kedua gambar"}), 422
    if face1 is None:
        return jsonify({"error": "Wajah tidak terdeteksi pada gambar pertama"}), 422
    if face2 is None:
        return jsonify({"error": "Wajah tidak terdeteksi pada gambar kedua"}), 422

    # Tensor → PIL (post_process=False → nilai 0-255, perlu clamp)
    to_pil = transforms.ToPILImage()
    face1_pil = to_pil(face1.cpu().clamp(0, 255).byte())
    face2_pil = to_pil(face2.cpu().clamp(0, 255).byte())

    # Embedding
    emb1 = get_embedding(face1_pil)
    emb2 = get_embedding(face2_pil)

    similarity = F.cosine_similarity(
        emb1.unsqueeze(0),
        emb2.unsqueeze(0),
        dim=1
    ).item()

    decision = "Same Person" if similarity >= THRESHOLD else "Different Person"

    return jsonify({
        "cosine_similarity": round(similarity, 4),
        "decision": decision,
        "threshold_used": THRESHOLD
    })

if __name__ == "__main__":
    # debug=False untuk keamanan
    app.run(debug=False, host="0.0.0.0", port=5000)