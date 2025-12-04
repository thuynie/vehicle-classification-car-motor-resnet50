import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns  # nếu chưa có thì: pip install seaborn

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ====== CẤU HÌNH ĐƯỜNG DẪN (SỬA CHO ĐÚNG VỚI PROJECT CỦA BẠN) ======
BASE_DIR = r"D:\PythonProject\BTL_XLA"
VAL_DIR = os.path.join(BASE_DIR, "val", "images")
MODEL_PATH = os.path.join(BASE_DIR, "models", "car_motor_resnet50_final.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "models", "class_names.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ====== LOAD CLASS NAMES ======
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print("class_names:", class_names)

# ====== TẠO VAL GENERATOR (giống train.py) ======
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False  # rất quan trọng để mapping y_true đúng
)

# ====== LOAD MODEL ======
model = keras.models.load_model(MODEL_PATH)
print("Đã load model từ:", MODEL_PATH)

# ====== DỰ ĐOÁN TRÊN TẬP VAL ======
val_steps = len(val_gen)
y_prob = model.predict(val_gen, steps=val_steps)
y_pred = np.argmax(y_prob, axis=1)
y_true = val_gen.classes  # nhãn thật

# ====== IN ACCURACY & REPORT ======
accuracy = np.mean(y_pred == y_true)
print(f"\n=== ĐÁNH GIÁ TRÊN TẬP VAL ===")
print(f"Accuracy: {accuracy * 100:.2f}%\n")

print("=== Classification report ===")
print(classification_report(y_true, y_pred, target_names=class_names))

# ====== CONFUSION MATRIX ======
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Val set")
plt.tight_layout()
plt.show()
