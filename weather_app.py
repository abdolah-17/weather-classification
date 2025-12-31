import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
import cv2
from tkinter import Tk, Button, Label, filedialog, StringVar, Frame
from PIL import Image, ImageTk

# =================================================
# Model paths (EDIT IF NEEDED)
# =================================================
MOBILENET_PATH = r"C:\Users\ckw10\Desktop\weather classification\mobilenet_weather_best (3).pth"
YOLO_PATH      = r"C:\Users\ckw10\Desktop\weather classification\yolo_weather_best.pt"

# =================================================
# Load MobileNetV2
# =================================================
def load_mobilenet():
    checkpoint = torch.load(MOBILENET_PATH, map_location="cpu")
    class_names = checkpoint["classes"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return model, class_names, transform


def load_yolo():
    return YOLO(YOLO_PATH)


def run_model(model_type):
    image_path = filedialog.askopenfilename(
        title="Select Weather Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not image_path:
        return

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        result_text.set("Error: Unable to read image")
        return

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ---------------- MobileNet ----------------
    if model_type == "mobilenet":
        model, class_names, transform = load_mobilenet()

        img_pil = Image.fromarray(img_rgb)
        img_tensor = transform(img_pil).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)

        confidence, class_id = torch.max(probs, dim=1)
        label = class_names[class_id.item()]

        result_text.set(
            f"Model: MobileNetV2\n"
            f"Prediction: {label}\n"
            f"Confidence: {confidence.item()*100:.2f}%"
        )

    # ---------------- YOLO ----------------
    else:
        model = load_yolo()
        results = model.predict(
            source=image_path,
            imgsz=224,
            verbose=False
        )

        probs = results[0].probs
        label = results[0].names[int(probs.top1)]
        confidence = float(probs.top1conf)

        result_text.set(
            f"Model: YOLOv8\n"
            f"Prediction: {label}\n"
            f"Confidence: {confidence*100:.2f}%"
        )

    show_image(img_rgb)

# =================================================
# Display image
# =================================================
def show_image(img_rgb):
    img_pil = Image.fromarray(img_rgb)
    img_pil = img_pil.resize((360, 360))
    img_tk = ImageTk.PhotoImage(img_pil)

    image_label.configure(image=img_tk)
    image_label.image = img_tk

# =================================================
# GUI (Final Version)
# =================================================
root = Tk()
root.title("Weather Classification Application")
root.geometry("560x740")
root.configure(bg="#f4f6f8")

# -------- Title --------
Label(
    root,
    text="Weather Classification",
    font=("Segoe UI", 22, "bold"),
    bg="#f4f6f8",
    fg="#2c3e50"
).pack(pady=15)

Label(
    root,
    text="Select a model and choose an image",
    font=("Segoe UI", 11),
    bg="#f4f6f8",
    fg="#555"
).pack()

# -------- Buttons --------
btn_frame = Frame(root, bg="#f4f6f8")
btn_frame.pack(pady=15)

Button(
    btn_frame,
    text="Use MobileNetV2",
    width=18,
    height=2,
    font=("Segoe UI", 11, "bold"),
    bg="#3498db",
    fg="white",
    relief="flat",
    command=lambda: run_model("mobilenet")
).grid(row=0, column=0, padx=10)

Button(
    btn_frame,
    text="Use YOLOv8",
    width=18,
    height=2,
    font=("Segoe UI", 11, "bold"),
    bg="#2ecc71",
    fg="white",
    relief="flat",
    command=lambda: run_model("yolo")
).grid(row=0, column=1, padx=10)

# -------- Image Box --------
image_frame = Frame(root, bg="white", bd=2, relief="groove")
image_frame.pack(pady=15)

image_label = Label(image_frame, bg="white")
image_label.pack(padx=10, pady=10)

# -------- Result Box (Large) --------
result_frame = Frame(
    root,
    bg="white",
    bd=2,
    relief="groove",
    width=480,
    height=160
)
result_frame.pack(padx=30, pady=15)
result_frame.pack_propagate(False)

result_text = StringVar()
result_text.set("No image selected")

result_label = Label(
    result_frame,
    textvariable=result_text,
    font=("Segoe UI", 12),
    bg="white",
    fg="#2c3e50",
    justify="left",
    anchor="nw",
    wraplength=460
)
result_label.pack(padx=10, pady=10, fill="both", expand=True)

# -------- Footer --------
Label(
    root,
    text="MobileNetV2 vs YOLOv8 - Weather Classification",
    font=("Segoe UI", 9),
    bg="#f4f6f8",
    fg="#888"
).pack(side="bottom", pady=10)

root.mainloop()
