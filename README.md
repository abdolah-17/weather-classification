# Weather Classification Application using AI

## 📋 Overview

This project provides a weather classification application using two different deep learning models:
- **MobileNetV2**: Lightweight and fast classification model
- **YOLOv8**: YOLO classification model

The application can classify weather images into 4 categories: Cloudy, Rain, Shine, and Sunrise.

## ✨ Features

- 🖼️ Easy-to-use graphical user interface (GUI)
- 🤖 Support for two deep learning models (MobileNetV2 and YOLOv8)
- 📊 Display classification results with confidence scores
- 🎯 Classify 4 weather categories: Cloudy, Rain, Shine, Sunrise
- 🚀 High performance and excellent accuracy

## 📁 Project Structure

```
vreimadinci/
├── weather_app.py                    # Main application
├── mobilenet_weather_best (3).pth    # Trained MobileNetV2 model
├── yolo_weather_best.pt              # Trained YOLOv8 model
├── yolo.ipynb                        # YOLOv8 training notebook
├── Untitled17 (1).ipynb              # MobileNetV2 training notebook
└── README.md                         # Documentation file
```

## 🔧 Requirements

### Required Libraries

```bash
torch
torchvision
ultralytics
opencv-python
pillow
tkinter
```

### Installation

```bash
pip install torch torchvision
pip install ultralytics
pip install opencv-python
pip install pillow
```

**Note**: `tkinter` is usually pre-installed with Python. If not:

- **Windows**: Should be available automatically
- **Linux**: `sudo apt-get install python3-tk`
- **macOS**: `brew install python-tk`

## 🚀 Usage

### 1. Running the Application

```bash
python weather_app.py
```

### 2. Using the Application

1. **Select Model**: Click on "Use MobileNetV2" or "Use YOLOv8" button
2. **Select Image**: A window will open to select a weather image
3. **View Results**: The image will be displayed with classification results and confidence score

### 3. Modifying Model Paths

If model files are in a different location, modify the paths in `weather_app.py`:

```python
MOBILENET_PATH = r"path/to/mobilenet_weather_best (3).pth"
YOLO_PATH      = r"path/to/yolo_weather_best.pt"
```

## 📊 Performance Results

### MobileNetV2
- **Training Accuracy**: 95.66%
- **Validation Accuracy**: 93.81%
- **Supported Classes**: Cloudy, Rain, Shine, Sunrise

### YOLOv8
- **Top-1 Accuracy**: 96.90%
- **Top-5 Accuracy**: 100%
- **Supported Classes**: Cloudy, Rain, Shine, Sunrise

## 🎓 Training

### Training MobileNetV2

Open `Untitled17 (1).ipynb` in Google Colab or Jupyter Notebook:

1. Download data from Kaggle
2. Split data into train/test (80/20)
3. Train model for 50 epochs
4. Save best model

### Training YOLOv8

Open `yolo.ipynb` in Google Colab or Jupyter Notebook:

1. Download data from Kaggle
2. Split data into train/test
3. Train YOLOv8 for 50 epochs
4. Evaluate and save model

## 📚 Dataset

The dataset used from Kaggle:
**Multiclass Weather Dataset** - [pratik2901/multiclass-weather-dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)

### Classes
- **Cloudy**: 300 images
- **Rain**: 215 images
- **Shine**: 253 images
- **Sunrise**: 357 images

## 🛠️ Technologies Used

- **Python 3.x**
- **PyTorch**: For building and training MobileNetV2
- **Ultralytics YOLOv8**: For building and training YOLOv8
- **OpenCV**: For image processing
- **Tkinter**: For graphical user interface
- **PIL/Pillow**: For image processing

## 📝 License

This project is open source and available for educational and research purposes.

## 👤 Author

This project was developed as part of a weather classification project using artificial intelligence.

## 🤝 Contributing

Contributions are welcome! Please open an issue or pull request.

## 📧 Contact

For inquiries or support, please open an issue in the repository.

---

**Note**: Make sure the trained model files (`mobilenet_weather_best (3).pth` and `yolo_weather_best.pt`) are in the same folder as the application or update the paths in the code.
