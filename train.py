import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import matplotlib.pyplot as plt


# ===================== CẤU HÌNH CƠ BẢN =====================
DATA_DIR = r"D:\PythonProject\BTL_XLA"  # thư mục gốc project
TRAIN_DIR = os.path.join(DATA_DIR, "train", "images")
VAL_DIR   = os.path.join(DATA_DIR, "val", "images")
MODEL_DIR = os.path.join(DATA_DIR, "models")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 20   # train head
EPOCHS_STAGE2 = 30   # fine-tune

os.makedirs(MODEL_DIR, exist_ok=True)Z

print("TensorFlow Version:", tf.__version__)
print("TRAIN_DIR:", TRAIN_DIR)
print("VAL_DIR:", VAL_DIR)


# ===================== TẠO DATA GENERATOR =====================
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2),
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

print("\n=== THÔNG TIN DATASET ===")
print("Số ảnh train:", train_generator.samples)
print("Số ảnh val  :", val_generator.samples)
print("Các lớp (class_indices):", train_generator.class_indices)

# Nếu không có ảnh thì dừng sớm
if train_generator.samples == 0 or val_generator.samples == 0:
    raise ValueError("Dataset rỗng! Kiểm tra lại đường dẫn TRAIN_DIR / VAL_DIR và cấu trúc thư mục.")


# ===================== LƯU TÊN CÁC LỚP =====================
class_names = list(train_generator.class_indices.keys())  # ví dụ: ['car', 'motor']
num_classes = len(class_names)

print("class_names:", class_names)
print("num_classes:", num_classes)

class_names_path = os.path.join(MODEL_DIR, "class_names.json")
with open(class_names_path, "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)
print(f"Đã lưu class_names vào: {class_names_path}")


# ===================== XÂY DỰNG MÔ HÌNH RESNET50 =====================
print("\n=== XÂY DỰNG MÔ HÌNH RESNET50 TRANSFER LEARNING ===")

# Base model ResNet50 (không gồm lớp fully connected cuối)
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=IMG_SIZE + (3,)
)

base_model.trainable = False  # giai đoạn 1: đóng băng toàn bộ ResNet50

inputs = layers.Input(shape=IMG_SIZE + (3,), name="input_image")
# Nếu muốn đúng chuẩn ResNet50 hơn thì thay x = inputs bằng preprocess_input(inputs).
x = inputs

x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
x = layers.Dropout(0.5, name="dropout_1")(x)
x = layers.Dense(1024, activation="relu", name="fc_1024")(x)
x = layers.Dropout(0.5, name="dropout_2")(x)
outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

model = models.Model(inputs=inputs, outputs=outputs, name="car_motor_resnet50")

model.summary(line_length=120)


# ===================== CALLBACKS =====================
checkpoint_path = os.path.join(MODEL_DIR, "best_model_stage2.h5")
checkpoint_cb = callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

earlystop_cb = callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    mode="max",
    restore_best_weights=True,
    verbose=1
)

reduce_lr_cb = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ===================== GIAI ĐOẠN 1: TRAIN HEAD =====================
print("\n===== GIAI ĐOẠN 1: Train head với base_model đóng băng =====")

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

steps_per_epoch = train_generator.samples // BATCH_SIZE
validation_steps = val_generator.samples // BATCH_SIZE

history_stage1 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS_STAGE1,
    validation_data=val_generator,
    validation_steps=validation_steps,
    callbacks=[reduce_lr_cb],
    verbose=1
)

# Lưu model sau stage 1 (tuỳ chọn)
model_stage1_path = os.path.join(MODEL_DIR, "model_stage1.h5")
model.save(model_stage1_path)
print(f"Đã lưu model sau GIAI ĐOẠN 1 tại: {model_stage1_path}")


# ===================== GIAI ĐOẠN 2: FINE-TUNE MỘT PHẦN RESNET50 =====================
print("\n===== GIAI ĐOẠN 2: Fine-tune một phần base_model =====")

base_model.trainable = True  # mở khóa toàn bộ

# Chỉ fine-tune các layer cuối, các layer đầu vẫn đóng băng để tránh overfit
fine_tune_at = len(base_model.layers) - 40  # fine-tune ~40 layer cuối

for i, layer in enumerate(base_model.layers):
    if i < fine_tune_at:
        layer.trainable = False
    else:
        layer.trainable = True

print("Số layer trong base_model:", len(base_model.layers))
print("Fine-tune từ layer index:", fine_tune_at)

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_stage2 = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS_STAGE2,
    validation_data=val_generator,
    validation_steps=validation_steps,
    callbacks=[checkpoint_cb, earlystop_cb, reduce_lr_cb],
    verbose=1
)

# Sau khi train xong: load lại best_model nếu cần
if os.path.exists(checkpoint_path):
    print(f"\nĐang load lại best model từ: {checkpoint_path}")
    best_model = tf.keras.models.load_model(checkpoint_path)
else:
    print("\nKhông tìm thấy checkpoint, dùng luôn model hiện tại.")
    best_model = model

final_model_path = os.path.join(MODEL_DIR, "car_motor_resnet50_final.h5")
best_model.save(final_model_path)
print(f"\n=== HOÀN TẤT TRAINING ===")
print(f"Model cuối cùng đã lưu tại: {final_model_path}")
print(f"Tên lớp (class_names) lưu tại: {class_names_path}")

# ============================================
# VẼ LEARNING CURVE (LOSS & ACCURACY)
# ============================================

def plot_learning_curves(history1, history2, save_dir):
    # Gộp loss 2 giai đoạn
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    # Gộp accuracy 2 giai đoạn
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]

    # Tạo vector epoch
    epochs = range(1, len(loss) + 1)

    # -------- VẼ LOSS --------
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss, label="Train loss")
    plt.plot(epochs, val_loss, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning Curve - Loss")
    plt.legend()
    plt.grid(True)
    loss_path = os.path.join(save_dir, "learning_curve_loss.png")
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print("Đã lưu biểu đồ loss tại:", loss_path)

    # -------- VẼ ACCURACY --------
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, acc, label="Train accuracy")
    plt.plot(epochs, val_acc, label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve - Accuracy")
    plt.legend()
    plt.grid(True)
    acc_path = os.path.join(save_dir, "learning_curve_accuracy.png")
    plt.tight_layout()
    plt.savefig(acc_path, dpi=150)
    plt.close()
    print("Đã lưu biểu đồ accuracy tại:", acc_path)


# GỌI HÀM VẼ (models_dir chính là thư mục bạn đang lưu .h5)
plot_learning_curves(history_stage1, history_stage2, MODEL_DIR)
