import os
import shutil
import random

# ==== CẤU HÌNH ĐƯỜNG DẪN VÀ TỈ LỆ CHIA ====

# Thư mục chứa dữ liệu gốc tải từ Kaggle (có 2 folder: cars, motorcycles)
SOURCE_DIR = r"D:\PythonProject\BTL_XLA\dataset\Vehicles"

# Thư mục project BTL_XLA
DEST_ROOT = r"D:\PythonProject\BTL_XLA"

# Ánh xạ tên folder gốc -> tên nhãn muốn dùng trong project
# cars        -> car
# motorcycles -> motor
CLASS_MAP = {
    "cars": "car",
    "motorcycles": "motor",
}

# Tỉ lệ train / val
TRAIN_RATIO = 0.8

# ==== HÀM HỖ TRỢ ====

def is_image_file(filename: str) -> bool:
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    return filename.lower().endswith(exts)


def split_and_copy():
    random.seed(123)  # để chạy lại vẫn chia giống nhau

    for src_name, dst_name in CLASS_MAP.items():
        src_folder = os.path.join(SOURCE_DIR, src_name)

        if not os.path.isdir(src_folder):
            print(f"[CẢNH BÁO] Không tìm thấy thư mục nguồn: {src_folder}")
            continue

        # Danh sách file ảnh
        files = [f for f in os.listdir(src_folder) if is_image_file(f)]
        n_total = len(files)

        if n_total == 0:
            print(f"[CẢNH BÁO] Không có ảnh trong: {src_folder}")
            continue

        random.shuffle(files)

        n_train = int(n_total * TRAIN_RATIO)
        train_files = files[:n_train]
        val_files = files[n_train:]

        # Thư mục đích
        train_dst = os.path.join(DEST_ROOT, "train", "images", dst_name)
        val_dst = os.path.join(DEST_ROOT, "val", "images", dst_name)
        os.makedirs(train_dst, exist_ok=True)
        os.makedirs(val_dst, exist_ok=True)

        # Copy file train
        print(f"Đang copy lớp '{src_name}' -> '{dst_name}'")
        print(f"  Tổng: {n_total} | Train: {len(train_files)} | Val: {len(val_files)}")

        for f in train_files:
            src_path = os.path.join(src_folder, f)
            dst_path = os.path.join(train_dst, f)
            shutil.copy2(src_path, dst_path)

        # Copy file val
        for f in val_files:
            src_path = os.path.join(src_folder, f)
            dst_path = os.path.join(val_dst, f)
            shutil.copy2(src_path, dst_path)

        print(f"  -> Hoàn thành lớp '{dst_name}'\n")

    print("=== HOÀN TẤT CHIA DATASET ===")


if __name__ == "__main__":
    split_and_copy()
