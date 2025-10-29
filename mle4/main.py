# ===============================================================
# 🧠 Handwritten Digit Recognition using scikit-learn + your image
# ===============================================================

# ✅ STEP 1 — Import Required Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from PIL import Image, ImageOps
import os

# ✅ STEP 2 — Load and Prepare Dataset
digits = load_digits()
X = digits.data
y = digits.target

# Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ✅ STEP 3 — Build and Train the Model
model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
model.fit(X_train, y_train)

# ✅ STEP 4 — Evaluate on Test Data
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy on Test Data: {acc * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ✅ STEP 5 — Define Prediction Function for Custom Image
def predict_from_image_path(model, image_path, scaler):
    # Open and convert to grayscale
    img = Image.open(image_path).convert("L")
    # Invert colors (white background, black digit)
    img = ImageOps.invert(img)
    # Resize to 8x8
    img = img.resize((8, 8))
    
    # Convert to NumPy array and scale to match training data
    img_data = np.asarray(img)
    img_data = img_data / 16.0  # Normalize pixel range roughly similar to digits dataset
    img_data = img_data.flatten().reshape(1, -1)

    # Predict
    img_data_scaled = scaler.transform(img_data)
    prediction = model.predict(img_data_scaled)
    probabilities = model.predict_proba(img_data_scaled)

    # Show image with prediction
    plt.imshow(np.asarray(img), cmap='gray')
    plt.title(f"🧠 Predicted Digit: {prediction[0]}\nConfidence: {np.max(probabilities)*100:.2f}%")
    plt.axis('off')
    plt.show()

    return prediction[0]

# ✅ STEP 6 — Upload Your Own Image
# If using Google Colab, uncomment this:
# from google.colab import files
# uploaded = files.upload()
# image_path = list(uploaded.keys())[0]  # get uploaded file name

# Otherwise, set the image path manually (local system)
image_path = "sample_images_201.png"  # 👈 change to your image name/path

# ✅ STEP 7 — Predict on Uploaded Image
if os.path.exists(image_path):
    predicted_number = predict_from_image_path(model, image_path, scaler)
    print(f"\n🔢 Final Predicted Number: {predicted_number}")
else:
    print("⚠️ Please upload your image first or provide a correct path.")
