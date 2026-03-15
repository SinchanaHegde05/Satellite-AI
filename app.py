"""
Satellite Image Super-Resolution — Uses YOUR trained SRGAN checkpoint
Loads checkpoint_epoch_010.pth from your satellite_sr project.
No retraining needed — loads in 2 seconds!
"""

import os, sys, time, base64
from io import BytesIO

import torch
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image, ImageEnhance
from torchvision import transforms

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Path to your trained checkpoint ──────────────────────────────────────────
# This points to the checkpoint you trained earlier
CHECKPOINT_PATH = r"C:\Users\sinch\Downloads\satellite_sr_project\satellite_sr\checkpoints\checkpoint_epoch_010.pth"

# Also add the satellite_sr project to path so we can import its Generator
SRGAN_PROJECT   = r"C:\Users\sinch\Downloads\satellite_sr_project\satellite_sr"

_state = {
    "ready"    : False,
    "generator": None,
    "error"    : None,
    "mode"     : None,   # "srgan" or "opencv_fallback"
}

DEVICE = "cpu"
SCALE  = 4


# ── Load Generator from satellite_sr project ─────────────────────────────────
def _load_srgan():
    try:
        # Add the satellite_sr folder to Python path so we can import Generator
        if SRGAN_PROJECT not in sys.path:
            sys.path.insert(0, SRGAN_PROJECT)

        from models.generator import Generator

        gen = Generator(scale_factor=SCALE, num_res_blocks=16).to(DEVICE)
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        gen.load_state_dict(ckpt["generator"])
        gen.eval()

        _state["generator"] = gen
        _state["ready"]     = True
        _state["mode"]      = "srgan"
        print("=" * 55)
        print("  ✅ YOUR SRGAN MODEL LOADED SUCCESSFULLY!")
        print(f"  Checkpoint: checkpoint_epoch_010.pth")
        print(f"  Device: CPU")
        print("=" * 55)

    except Exception as e:
        print(f"⚠  SRGAN load failed: {e}")
        print("   Falling back to OpenCV enhancement...")
        _load_opencv_fallback()


def _load_opencv_fallback():
    """Fallback if checkpoint can't be loaded."""
    _state["ready"] = True
    _state["mode"]  = "opencv_fallback"
    print("✅ OpenCV fallback ready.")


# ── Image helpers ─────────────────────────────────────────────────────────────
def _pil_to_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _enhance_srgan(img_pil: Image.Image) -> Image.Image:
    """Run image through your trained SRGAN generator."""
    gen = _state["generator"]

    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    with torch.no_grad():
        t   = to_tensor(img_pil.convert("RGB")).unsqueeze(0).to(DEVICE)
        out = gen(t)
        out = (out.squeeze(0).clamp(-1, 1) + 1.0) / 2.0

    result = transforms.ToPILImage()(out.cpu())

    # Small post-process boost for extra clarity
    result = ImageEnhance.Sharpness(result).enhance(1.3)
    result = ImageEnhance.Contrast(result).enhance(1.1)
    return result


def _enhance_opencv(img_pil: Image.Image) -> Image.Image:
    """OpenCV fallback enhancement."""
    import cv2
    w, h   = img_pil.size
    img_np = np.array(img_pil.convert("RGB"))
    img_np = cv2.fastNlMeansDenoisingColored(img_np, None, 6, 6, 7, 21)
    up     = cv2.resize(img_np, (w * SCALE, h * SCALE), interpolation=cv2.INTER_LANCZOS4)
    blur   = cv2.GaussianBlur(up, (0, 0), 1.5)
    sharp  = cv2.addWeighted(up, 1.8, blur, -0.8, 0)
    lab    = cv2.cvtColor(sharp, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab    = cv2.merge([clahe.apply(l), a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def enhance_image(img_pil: Image.Image) -> Image.Image:
    if _state["mode"] == "srgan":
        return _enhance_srgan(img_pil)
    else:
        return _enhance_opencv(img_pil)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ready")
def api_ready():
    return jsonify({
        "ready": _state["ready"],
        "mode" : _state["mode"],
        "error": _state["error"],
    })


@app.route("/api/enhance", methods=["POST"])
def api_enhance():
    if not _state["ready"]:
        return jsonify({"error": "System not ready."}), 503
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    try:
        img = Image.open(request.files["image"].stream).convert("RGB")
        ow, oh = img.size

        # Cap to 256px for SRGAN (keeps it under 5 seconds on CPU)
        # For opencv fallback allow 512px
        MAX_DIM = 256 if _state["mode"] == "srgan" else 512
        if max(ow, oh) > MAX_DIM:
            ratio = MAX_DIM / max(ow, oh)
            img   = img.resize((int(ow * ratio), int(oh * ratio)), Image.LANCZOS)
            ow, oh = img.size

        t0      = time.time()
        enh     = enhance_image(img)
        elapsed = round(time.time() - t0, 2)

        return jsonify({
            "original" : _pil_to_b64(img),
            "enhanced" : _pil_to_b64(enh),
            "orig_size": f"{ow} × {oh} px",
            "enh_size" : f"{enh.width} × {enh.height} px",
            "time"     : elapsed,
            "model"    : "SRGAN (your trained model)" if _state["mode"] == "srgan" else "OpenCV Enhanced",
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 55)
    print("  Satellite SR — Loading YOUR trained SRGAN...")
    print("=" * 55)
    _load_srgan()
    print("🌐  Open: http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
