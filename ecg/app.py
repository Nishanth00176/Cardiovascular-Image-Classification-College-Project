from pathlib import Path
import json
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
PAGE = """<!doctype html><title>ECG image research demo</title>
<h1>ECG image research demo</h1><p>Educational use only. Not for diagnosis.</p>
<form method=post enctype=multipart/form-data><input type=file name=image accept="image/*" required>
<button>Classify image</button></form>{% if result %}<p>{{ result }}</p>{% endif %}"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        from PIL import Image, UnidentifiedImageError
        import tensorflow as tf
        model_path = Path("artifacts/ecg.keras")
        labels_path = Path("artifacts/labels.json")
        if not model_path.exists() or not labels_path.exists():
            return "Train a model first. See README.", 503
        try:
            image = Image.open(request.files["image"]).convert("RGB").resize((224, 224))
            x = np.asarray(image, dtype="float32")[None, ...] / 255.0
        except (KeyError, OSError, UnidentifiedImageError):
            return "Invalid image", 400
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        model = tf.keras.models.load_model(model_path, compile=False)
        scores = model.predict(x, verbose=0)[0]
        result = "Research model class: " + labels[int(np.argmax(scores))]
    return render_template_string(PAGE, result=result)

if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
