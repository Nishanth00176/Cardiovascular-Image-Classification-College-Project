"""Local research demo. Uploaded images are processed in memory and not saved."""
import io
import os
from pathlib import Path

import torch
from flask import Flask, render_template_string, request
from PIL import Image, UnidentifiedImageError

from train import image_transform, make_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
_model = None
_classes = None
PAGE = """<!doctype html><html><head><title>Retinal image research demo</title></head>
<body><h1>Retinal image research demo</h1>
<p>Educational use only. This output is not a medical diagnosis.</p>
<form method="post" enctype="multipart/form-data">
<input type="file" name="image" accept="image/png,image/jpeg" required>
<button type="submit">Run model</button></form>
{% if result %}<p>{{ result }}</p>{% endif %}
{% if error %}<p>{{ error }}</p>{% endif %}</body></html>"""


def load_model():
    global _model, _classes
    if _model is None:
        path = Path(os.environ.get("MODEL_PATH", "artifacts/model.pt"))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        classes = checkpoint["classes"]
        model = make_model(len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _model, _classes = model, classes
    return _model, _classes


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        upload = request.files.get("image")
        try:
            if upload is None or not upload.filename:
                raise ValueError("Select an image.")
            with Image.open(io.BytesIO(upload.read())) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise ValueError("Use a PNG or JPEG image.")
                tensor = image_transform()(image.convert("RGB")).unsqueeze(0)
            model, classes = load_model()
            with torch.no_grad():
                score = model(tensor).softmax(1)[0]
                index = int(score.argmax())
            result = f"Predicted folder label: {classes[index]} (model score {score[index]:.1%})"
        except (ValueError, UnidentifiedImageError, OSError, RuntimeError, KeyError):
            error = "Image or local model could not be loaded. Check the input and checkpoint."
    return render_template_string(PAGE, result=result, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
