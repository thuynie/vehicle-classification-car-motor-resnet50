import os
import json
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.models import load_model

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk


# =============================
# CẤU HÌNH ĐƯỜNG DẪN MODEL
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "car_motor_resnet50_final.h5")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")


# =============================
# LOAD MODEL & CLASS NAMES
# =============================
print("Đang load model từ:", MODEL_PATH)
model = load_model(MODEL_PATH)
print("Đã load xong model!")

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print("class_names:", class_names)

IMG_SIZE = (224, 224)


def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(img_path):
    img_array = preprocess_image(img_path)
    preds = model.predict(img_array)
    probs = tf.nn.softmax(preds[0]).numpy()

    best_idx = int(np.argmax(probs))
    best_label = class_names[best_idx]
    best_prob = float(probs[best_idx])
    probs_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    return best_label, best_prob, probs_dict


# =============================
# GIAO DIỆN TKINTER ĐẸP HƠN
# =============================
class CarMotorModernApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Nhận diện Ô tô / Xe máy - ResNet50")
        self.root.geometry("1000x650")
        self.root.minsize(900, 600)

        # màu chủ đạo (dark-ish)
        self.bg_color = "#181824"
        self.card_bg = "#232338"
        self.accent = "#4C8BF5"
        self.text_primary = "#FFFFFF"
        self.text_secondary = "#A0A0B8"

        self.root.configure(bg=self.bg_color)

        # style ttk
        self.style = ttk.Style(self.root)
        self.style.theme_use("clam")

        self.style.configure(
            "TFrame",
            background=self.bg_color,
        )
        self.style.configure(
            "Card.TFrame",
            background=self.card_bg,
            relief="flat",
        )
        self.style.configure(
            "TLabel",
            background=self.bg_color,
            foreground=self.text_primary,
            font=("Segoe UI", 10),
        )
        self.style.configure(
            "Title.TLabel",
            font=("Segoe UI Semibold", 20),
            foreground=self.text_primary,
            background=self.bg_color,
        )
        self.style.configure(
            "SubTitle.TLabel",
            font=("Segoe UI", 11),
            foreground=self.text_secondary,
            background=self.bg_color,
        )
        self.style.configure(
            "CardTitle.TLabel",
            font=("Segoe UI Semibold", 14),
            foreground=self.text_primary,
            background=self.card_bg,
        )
        self.style.configure(
            "Result.TLabel",
            font=("Segoe UI Semibold", 18),
            foreground=self.text_primary,
            background=self.card_bg,
        )
        self.style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=6,
        )
        self.style.configure(
            "Accent.TButton",
            foreground="white",
            background=self.accent,
            bordercolor=self.accent,
            focusthickness=3,
            focuscolor=self.accent,
        )
        self.style.map(
            "Accent.TButton",
            background=[("active", "#3a6fd0")],
            foreground=[("disabled", "#cccccc")],
        )
        self.style.configure(
            "Horizontal.TProgressbar",
            troughcolor="#1c1c2b",
            background=self.accent,
            bordercolor="#1c1c2b",
            lightcolor=self.accent,
            darkcolor=self.accent,
        )

        # giữ reference ảnh
        self.tk_img = None

        # ========= LAYOUT CHÍNH =========
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 10))

        title_label = ttk.Label(
            header_frame,
            text="Car / Motor Classifier",
            style="Title.TLabel",
        )
        title_label.pack(anchor=tk.W)

        subtitle_label = ttk.Label(
            header_frame,
            text="Nhận diện ô tô và xe máy bằng mô hình ResNet50 (Transfer Learning)",
            style="SubTitle.TLabel",
        )
        subtitle_label.pack(anchor=tk.W, pady=(4, 0))

        # Body: chia 2 cột
        body_frame = ttk.Frame(main_frame)
        body_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        body_frame.columnconfigure(0, weight=3)
        body_frame.columnconfigure(1, weight=2)
        body_frame.rowconfigure(0, weight=1)

        # ======= CỘT TRÁI: Ảnh =======
        left_card = ttk.Frame(body_frame, style="Card.TFrame")
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        left_card.pack_propagate(False)

        left_title = ttk.Label(
            left_card,
            text="Ảnh đầu vào",
            style="CardTitle.TLabel",
        )
        left_title.pack(anchor=tk.W, padx=16, pady=(12, 4))

        # khung hiển thị ảnh
        self.image_container = tk.Frame(left_card, bg="#101019", bd=0, highlightthickness=0)
        self.image_container.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 16))

        self.image_label = tk.Label(
            self.image_container,
            text="Hãy chọn 1 ảnh từ máy của bạn\n(.jpg, .jpeg, .png, .bmp)",
            fg=self.text_secondary,
            bg="#101019",
            font=("Segoe UI", 11),
            justify=tk.CENTER,
        )
        self.image_label.pack(expand=True)

        # ======= CỘT PHẢI: Kết quả + nút =======
        right_card = ttk.Frame(body_frame, style="Card.TFrame")
        right_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        right_card.columnconfigure(0, weight=1)

        right_title = ttk.Label(
            right_card,
            text="Kết quả dự đoán",
            style="CardTitle.TLabel",
        )
        right_title.grid(row=0, column=0, sticky="w", padx=16, pady=(12, 4))

        # Label kết quả chính
        self.pred_label = ttk.Label(
            right_card,
            text="Chưa có dự đoán",
            style="Result.TLabel",
        )
        self.pred_label.grid(row=1, column=0, sticky="w", padx=16, pady=(10, 4))

        # progress bar xác suất
        prob_frame = ttk.Frame(right_card, style="Card.TFrame")
        prob_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 4))

        prob_text = ttk.Label(
            prob_frame,
            text="Độ tự tin của mô hình",
            style="SubTitle.TLabel",
        )
        prob_text.pack(anchor=tk.W)

        self.prob_bar = ttk.Progressbar(
            prob_frame,
            orient="horizontal",
            mode="determinate",
            length=100,
            maximum=100,
        )
        self.prob_bar.pack(fill=tk.X, pady=(4, 0))

        self.prob_value_label = ttk.Label(
            prob_frame,
            text="0%",
            style="SubTitle.TLabel",
        )
        self.prob_value_label.pack(anchor=tk.E, pady=(2, 0))

        # chi tiết xác suất từng lớp
        detail_frame = ttk.Frame(right_card, style="Card.TFrame")
        detail_frame.grid(row=3, column=0, sticky="nsew", padx=16, pady=(10, 10))
        right_card.rowconfigure(3, weight=1)

        detail_title = ttk.Label(
            detail_frame,
            text="Xác suất từng lớp",
            style="SubTitle.TLabel",
        )
        detail_title.pack(anchor=tk.W, pady=(0, 4))

        self.detail_text = tk.Text(
            detail_frame,
            height=6,
            bg="#181824",
            fg=self.text_primary,
            relief=tk.FLAT,
            font=("Consolas", 10),
            wrap="none",
        )
        self.detail_text.pack(fill=tk.BOTH, expand=True)
        self.detail_text.insert("1.0", "(Chưa có dữ liệu)\n")
        self.detail_text.config(state=tk.DISABLED)

        # khu vực nút
        button_frame = ttk.Frame(right_card, style="Card.TFrame")
        button_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 16))

        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

        self.btn_select = ttk.Button(
            button_frame,
            text="Chọn ảnh từ máy",
            style="Accent.TButton",
            command=self.select_image,
        )
        self.btn_select.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.btn_quit = ttk.Button(
            button_frame,
            text="Thoát",
            command=self.root.quit,
        )
        self.btn_quit.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        # Footer nhỏ
        footer = ttk.Label(
            main_frame,
            text="BTL Xử lý ảnh số - ResNet50 Transfer Learning • car / motor",
            style="SubTitle.TLabel",
        )
        footer.pack(anchor=tk.E, pady=(6, 0))

    # =============================
    # HÀM CHỌN ẢNH + HIỂN THỊ + DỰ ĐOÁN
    # =============================
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[
                ("Image files", "*.jpg;*.jpeg;*.png;*.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        try:
            self.show_image(file_path)
            label, prob, probs_dict = predict_image(file_path)
            self.update_result(label, prob, probs_dict)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không xử lý được ảnh:\n{e}")

    def show_image(self, img_path):
        img = Image.open(img_path).convert("RGB")

        # lấy kích thước container để scale
        container_w = self.image_container.winfo_width() or 600
        container_h = self.image_container.winfo_height() or 400

        max_w = container_w - 40
        max_h = container_h - 40
        img.thumbnail((max_w, max_h))

        self.tk_img = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.tk_img, text="")
        self.image_label.pack(expand=True)

    def update_result(self, label, prob, probs_dict):
        # đổi màu theo CAR / MOTOR
        label_upper = label.upper()
        if label_lower := label.lower() == "car":
            color = "#3CCF4E"  # xanh lá
            label_text = "Kết quả: CAR (Ô tô)"
        elif label_lower == "motor":
            color = "#F5A623"  # cam
            label_text = "Kết quả: MOTOR (Xe máy)"
        else:
            color = self.accent
            label_text = f"Kết quả: {label_upper}"

        # Cập nhật label kết quả
        self.pred_label.config(text=label_text, foreground=color)

        # Cập nhật progress bar
        prob_percent = prob * 100.0
        self.prob_bar["value"] = prob_percent
        self.prob_value_label.config(text=f"{prob_percent:.1f}%")

        # Cập nhật text chi tiết
        self.detail_text.config(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert("1.0", "Lớp    | Xác suất\n")
        self.detail_text.insert("2.0", "--------------------\n")

        # sort theo xác suất giảm dần
        sorted_items = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
        line_idx = 3
        for cls, p in sorted_items:
            self.detail_text.insert(
                f"{line_idx}.0",
                f"{cls:<7} | {p*100:6.2f}%\n",
            )
            line_idx += 1

        self.detail_text.config(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    app = CarMotorModernApp(root)
    root.mainloop()
