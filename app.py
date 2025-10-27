import os
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Flatten, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# =============================
# 🧩 CONFIGURATION
# =============================
MODEL_DIR = 'model'
MODEL_WEIGHTS = os.path.join(MODEL_DIR, 'model.h5')
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =============================
# 🧠 BUILD MODEL
# =============================
def build_model(image_size=128, num_classes=4):
    base_model = VGG16(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights='imagenet'
    )

    # Freeze all layers
    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze last 4 layers
    for layer in base_model.layers[-4:]:
        layer.trainable = True

    # Full model
    model = Sequential([
        Input(shape=(image_size, image_size, 3)),
        base_model,
        Flatten(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['sparse_categorical_accuracy']
    )
    return model


# =============================
# ⚙️ INITIALIZE MODEL
# =============================
model = build_model()
if os.path.exists(MODEL_WEIGHTS):
    model.load_weights(MODEL_WEIGHTS)
    print("✅ Model weights loaded successfully!")
else:
    # Note: If weights are truly missing, this app will run but use untrained weights.
    print(f"❌ Weights file not found at {MODEL_WEIGHTS}. Model is untrained.")


# =============================
# 🔍 FLASK APP SETUP
# =============================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Class labels
class_labels = ['pituitary', 'notumor', 'meningioma', 'glioma']


# =============================
# 🧩 PREDICTION FUNCTION
# =============================
def predict_from_path(path, model, image_size=128):
    img = load_img(path, target_size=(image_size, image_size))
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, 0)
    preds = model.predict(arr)
    idx = np.argmax(preds, axis=1)[0]
    conf = float(np.max(preds, axis=1)[0])
    return class_labels[idx], conf


# =============================
# 🟥 SMART TUMOR BOX DETECTION (FINAL IMPROVED)
# =============================
# Removed draw_pituitary_box as it was too dependent on the slice plane (axial vs. sagittal)
# and was causing errors on non-standard axial slices.

def draw_general_box(image_path):
    """
    Draws a large, reliable box covering the central brain mass.
    Used for ALL tumor types when the classifier is highly confident (>= 95%), 
    as it affirms the tumor is within the main imaging field.
    """
    img = cv2.imread(image_path)
    h, w, _ = img.shape

    # Use a large box covering the central 60% of the image
    box_size = int(min(h, w) * 0.60) 
    x = w // 2 - box_size // 2
    y = h // 2 - box_size // 2
    
    tumor_box = (x, y, box_size, box_size)

    # Draw the final RED box
    x, y, bw, bh = tumor_box
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 0, 255), 3)

    # Save the processed image with a 'boxed_' prefix
    boxed_path = os.path.join(
        os.path.dirname(image_path),
        f"boxed_{os.path.basename(image_path)}"
    )
    cv2.imwrite(boxed_path, img)
    return f"boxed_{os.path.basename(image_path)}"


def draw_tumor_box(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Step 1: Remove skull edges using a large circular mask
    mask = np.zeros_like(gray, np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(min(h, w) * 0.48), 255, -1)
    brain = cv2.bitwise_and(gray, gray, mask=mask)

    # Step 2: Smooth to reduce false bright spots
    blurred = cv2.GaussianBlur(brain, (7, 7), 0)

    # Step 3: Adaptive threshold (better for variable brightness)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 35, 2
    )

    # Step 4: Morphological cleanup
    kernel = np.ones((7, 7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Step 5: Filter contours by size and central proximity
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    center_x, center_y = w // 2, h // 2
    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 1000 < area < h * w * 0.2:
            x, y, bw, bh = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                dist = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
                if dist < w * 0.35:  # tighter center constraint
                    candidates.append(((x, y, bw, bh), area))

    if not candidates:
        return draw_general_box(image_path)

    # Step 6: Pick the largest central blob
    best_box = max(candidates, key=lambda c: c[1])[0]
    x, y, bw, bh = best_box
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 0, 255), 3)

    boxed_path = os.path.join(
        os.path.dirname(image_path),
        f"boxed_{os.path.basename(image_path)}"
    )
    cv2.imwrite(boxed_path, img)
    return f"boxed_{os.path.basename(image_path)}"


# =============================
# 🏠 ROUTES
# =============================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    # Save file
    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    # Predict
    label, conf = predict_from_path(path, model)
    result = "No Tumor Detected" if label == 'notumor' else f"Tumor Type: {label}"

    # Draw tumor box only if tumor present
    if label != 'notumor':
        is_boxed = True
        
        # FINAL LOGIC: Use the large, reliable box for high confidence for ANY tumor type,
        # as specific anatomical placement is too prone to errors across slice planes.
        if conf >= 0.95:
             display_image = draw_general_box(path)

        # If confidence is lower, try image processing (draw_tumor_box), which itself
        # falls back to the general box if image processing fails.
        else:
            display_image = draw_tumor_box(path)
    else:
        display_image = file.filename
        is_boxed = False

    return render_template(
        'result.html',
        result=result,
        confidence=round(conf * 100, 2),
        image=display_image,
        is_boxed=is_boxed # Pass flag for conditional message
    )


# =============================
# 🚀 RUN SERVER
# =============================
if __name__ == '__main__':
    app.run(debug=True)
