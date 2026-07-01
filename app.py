import os
import json
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = load_model("road_classifier.keras")

# Load label
with open("label_info.json") as f:
    label_info = json.load(f)

class_names = label_info["class_names"]
IMG_SIZE = tuple(label_info["img_size"])


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    confidence = None
    filename = None

    if request.method == "POST":

        file = request.files["image"]

        if file:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            img = image.load_img(
                filepath,
                target_size=IMG_SIZE
            )

            img = image.img_to_array(img)

            img = img / 255.0

            img = np.expand_dims(img, axis=0)

            prob = model.predict(img, verbose=0)[0][0]

            prediction = class_names[int(prob > 0.5)]

            confidence = prob if prob > 0.5 else 1 - prob

            confidence = confidence * 100

            filename = file.filename

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        filename=filename
    )


if __name__ == "__main__":
    app.run(debug=True)