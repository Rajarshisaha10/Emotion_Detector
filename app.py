import os
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "face_emotion_classification.keras"
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Facial Emotion Classifier")
        self.root.geometry("720x560")
        self.root.resizable(False, False)

        self.selected_image_path = None
        self.model = None
        self.photo_image = None

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        self.root.configure(bg="#f5f7fb")

        title = tk.Label(
            self.root,
            text="Facial Emotion Classification",
            font=("Segoe UI", 20, "bold"),
            bg="#f5f7fb",
            fg="#1f2937",
        )
        title.pack(pady=(20, 10))

        subtitle = tk.Label(
            self.root,
            text="Upload a face image and let the model predict the emotion.",
            font=("Segoe UI", 11),
            bg="#f5f7fb",
            fg="#4b5563",
        )
        subtitle.pack(pady=(0, 18))

        button_frame = tk.Frame(self.root, bg="#f5f7fb")
        button_frame.pack(pady=6)

        tk.Button(
            button_frame,
            text="Choose Image",
            width=16,
            height=1,
            font=("Segoe UI", 10, "bold"),
            bg="#2563eb",
            fg="white",
            relief="flat",
            command=self.choose_image,
        ).pack(side=tk.LEFT, padx=8)

        tk.Button(
            button_frame,
            text="Predict Emotion",
            width=16,
            height=1,
            font=("Segoe UI", 10, "bold"),
            bg="#16a34a",
            fg="white",
            relief="flat",
            command=self.predict_emotion,
        ).pack(side=tk.LEFT, padx=8)

        preview_frame = tk.LabelFrame(
            self.root,
            text="Selected Image",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#374151",
            padx=12,
            pady=12,
        )
        preview_frame.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

        self.image_label = tk.Label(preview_frame, bg="#ffffff")
        self.image_label.pack(fill=tk.BOTH, expand=True)

        result_frame = tk.LabelFrame(
            self.root,
            text="Prediction",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#374151",
            padx=12,
            pady=12,
        )
        result_frame.pack(padx=20, pady=(0, 20), fill=tk.X)

        self.result_var = tk.StringVar(value="No image selected yet")
        self.result_label = tk.Label(
            result_frame,
            textvariable=self.result_var,
            font=("Segoe UI", 12),
            bg="#ffffff",
            wraplength=650,
            justify=tk.LEFT,
        )
        self.result_label.pack(anchor=tk.W)

        self.status_var = tk.StringVar(value="Status: waiting for image")
        self.status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            bg="#f5f7fb",
            fg="#6b7280",
        )
        self.status_label.pack(pady=(0, 12))

    def _load_model(self):
        if not MODEL_PATH.exists():
            self.status_var.set("Status: model file not found")
            messagebox.showerror("Model Missing", f"Could not find {MODEL_PATH}")
            return

        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.status_var.set("Status: model loaded successfully")
        except Exception as exc:
            self.status_var.set("Status: failed to load model")
            messagebox.showerror("Model Error", f"Unable to load the model.\n{exc}")

    def choose_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if not file_path:
            return

        self.selected_image_path = file_path
        self._display_image(file_path)
        self.result_var.set("Image selected. Click 'Predict Emotion' to classify it.")
        self.status_var.set(f"Status: loaded {os.path.basename(file_path)}")

    def _display_image(self, file_path):
        try:
            image = Image.open(file_path).convert("RGB")
            image = image.resize((320, 320))
            self.photo_image = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo_image)
        except Exception as exc:
            messagebox.showerror("Image Error", f"Unable to display the image.\n{exc}")

    def predict_emotion(self):
        if self.model is None:
            messagebox.showwarning("Model Not Ready", "The model has not loaded yet.")
            return

        if not self.selected_image_path:
            messagebox.showwarning("No Image", "Please choose an image first.")
            return

        try:
            image = Image.open(self.selected_image_path).convert("L")
            image = image.resize((48, 48))
            image_array = np.asarray(image, dtype=np.float32) / 255.0
            image_array = np.expand_dims(image_array, axis=(0, -1))

            prediction = self.model.predict(image_array, verbose=0)[0]
            index = int(np.argmax(prediction))
            confidence = float(prediction[index]) * 100
            emotion = CLASS_NAMES[index]

            self.result_var.set(
                f"Predicted emotion: {emotion.title()}\nConfidence: {confidence:.2f}%"
            )
            self.status_var.set("Status: prediction complete")
        except Exception as exc:
            self.status_var.set("Status: prediction failed")
            messagebox.showerror("Prediction Error", f"Unable to predict the emotion.\n{exc}")


if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionApp(root)
    root.mainloop()
