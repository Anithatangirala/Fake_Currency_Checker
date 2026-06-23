# 🏦 Fake Currency Detection System

An AI-powered deep learning system that detects counterfeit Indian currency using computer vision and transfer learning techniques.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Training](#training)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a binary classification system to distinguish between real and fake Indian currency notes using deep learning. The system uses MobileNetV2 as the base model with transfer learning, achieving approximately 85% accuracy on the test set.

## ✨ Features

- **Real-time Detection**: Upload images and get instant predictions
- **User-friendly Interface**: Clean Streamlit web application
- **High Accuracy**: ~85% test accuracy using transfer learning
- **Data Augmentation**: Comprehensive image augmentation for better generalization
- **Cross-platform**: Works on Windows, macOS, and Linux

## 📁 Project Structure

```
Fake-Currency-Checker-main/
├── Deploy.py                          # Streamlit web application
├── Fake Currency Detection.ipynb      # Jupyter notebook for training
├── Fake-currency.keras               # Trained model file
├── Indian Currency Dataset/          # Dataset directory
│   ├── train/                        # Training data
│   │   ├── fake/                     # Fake currency images
│   │   └── real/                     # Real currency images
│   ├── validation/                   # Validation data
│   │   ├── fake/
│   │   └── real/
│   └── test/                         # Test data
│       ├── fake/
│       └── real/
├── requirements.txt                  # Python dependencies
├── setup.py                         # Automated setup script
├── test_system.py                   # System verification
├── QUICKSTART.md                    # Quick start guide
└── README.md                        # This file
```

## 🔧 Prerequisites

- **Python**: 3.8, 3.9, 3.10, 3.11, or 3.12 (3.13 not yet fully supported)
- **RAM**: 4GB+ (8GB recommended)
- **Storage**: 2GB+ free space
- **GPU**: Optional (for faster training)

## 📦 Installation

### Step 1: Check Python Version
```bash
python --version
# or
python3 --version
```

**⚠️ Important**: If you have Python 3.13, you'll need to use Python 3.12 or earlier:
```bash
# On macOS with Homebrew
brew install python@3.12

# On Ubuntu/Debian
sudo apt install python3.12

# On Windows, download from python.org
```

### Step 2: Clone the Repository
```bash
git clone https://github.com/yourusername/Fake-Currency-Checker-main.git
cd Fake-Currency-Checker-main
```

### Step 3: Create Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Verify activation (you should see (venv) in your terminal)
```

### Step 4: Upgrade pip
```bash
pip install --upgrade pip
```

### Step 5: Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt
```

### Step 6: Verify Installation
```bash
# Test if everything is working
python test_system.py
```

## 🚀 Usage

### Option 1: Run the Web Application (Recommended)

1. **Activate Virtual Environment** (if not already activated):
   ```bash
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Start the Streamlit app**:
   ```bash
   streamlit run Deploy.py
   ```

3. **Open your browser** and navigate to `http://localhost:8501`

4. **Upload an image** of Indian currency using the file uploader

5. **Click "Detect"** to get the prediction

### Option 2: Use the Jupyter Notebook

1. **Activate Virtual Environment**:
   ```bash
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

3. **Open the notebook** `Fake Currency Detection.ipynb`

4. **Run all cells** to train the model from scratch

### Option 3: Command Line Usage

1. **Activate Virtual Environment**:
   ```bash
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Create a prediction script**:
   ```python
   from tensorflow.keras.models import load_model
   import cv2
   import numpy as np

   def predict_currency_from_path(image_path):
       model = load_model('Fake-currency.keras')
       image = cv2.imread(image_path)
       image = cv2.resize(image, (224, 224))
       image = image / 255.0
       image = np.expand_dims(image, axis=0)
       
       prediction = model.predict(image)
       return "Real Currency" if prediction[0][0] >= 0.5 else "Fake Currency"

   # Usage
   result = predict_currency_from_path("path/to/your/image.jpg")
   print(f"Prediction: {result}")
   ```

## 🧠 Model Architecture

### Base Model
- **MobileNetV2**: Pre-trained on ImageNet
- **Input Shape**: (224, 224, 3)
- **Transfer Learning**: Base layers frozen during training

### Custom Layers
```python
flatten_layer = tf.keras.layers.Flatten()(base_model.output)
dropout_layer = tf.keras.layers.Dropout(0.5)(flatten_layer)
output_layer = tf.keras.layers.Dense(1, activation='sigmoid')(dropout_layer)
```

### Training Configuration
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy
- **Epochs**: 5
- **Batch Size**: 32

## 📊 Dataset

### Structure
- **Total Images**: ~317
- **Training**: 150 images (75 fake, 75 real)
- **Validation**: 60 images (30 fake, 30 real)
- **Testing**: 107 images (various fake/real ratios)

### Data Augmentation
```python
ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
```

## 🎓 Training

### Performance Metrics
- **Training Accuracy**: ~89%
- **Validation Accuracy**: ~83%
- **Test Accuracy**: ~85%
- **Training Loss**: 0.34
- **Test Loss**: 0.51

### Training Process
1. Data is split into train/validation/test sets
2. Images are preprocessed and augmented
3. MobileNetV2 base model is loaded and frozen
4. Custom classification head is added
5. Model is trained for 5 epochs
6. Model is saved as `Fake-currency.keras`

## 🔌 API Reference

### Streamlit Functions

#### `preprocess_image(image)`
Preprocesses uploaded image for model input.
- **Parameters**: `image` (numpy array)
- **Returns**: Preprocessed image array

#### `predict_currency(image)`
Predicts whether currency is real or fake.
- **Parameters**: `image` (numpy array)
- **Returns**: Prediction array

### Notebook Functions

#### `load_and_preprocess_image(image_path, target_size=(224, 224))`
Loads and preprocesses image from file path.
- **Parameters**: 
  - `image_path` (str): Path to image file
  - `target_size` (tuple): Target dimensions
- **Returns**: Preprocessed image array

#### `predict_currency(image_path, model)`
Predicts currency authenticity from file path.
- **Parameters**:
  - `image_path` (str): Path to image file
  - `model`: Trained Keras model
- **Returns**: String ("Real Currency" or "Fake Currency")

## 🛠️ Troubleshooting

### Common Issues

1. **Python Version Error**:
   ```bash
   # Check your Python version
   python --version
   
   # If using Python 3.13, install Python 3.12
   # On macOS: brew install python@3.12
   # On Ubuntu: sudo apt install python3.12
   ```

2. **Model Loading Error**:
   ```bash
   # Ensure the model file exists
   ls -la Fake-currency.keras
   ```

3. **Memory Issues**:
   ```bash
   # Reduce batch size in training
   batch_size = 16  # Instead of 32
   ```

4. **CUDA/GPU Issues**:
   ```bash
   # Install CPU-only TensorFlow
   pip uninstall tensorflow
   pip install tensorflow-cpu
   ```

5. **Streamlit Port Issues**:
   ```bash
   # Use different port
   streamlit run Deploy.py --server.port 8502
   ```

6. **Virtual Environment Issues**:
   ```bash
   # Deactivate and reactivate
   deactivate
   source venv/bin/activate  # On macOS/Linux
   venv\Scripts\activate     # On Windows
   ```

7. **Package Installation Issues**:
   ```bash
   # Clear pip cache and reinstall
   pip cache purge
   pip install -r requirements.txt --force-reinstall
   ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset: Indian Currency Dataset
- Base Model: MobileNetV2 (Google)
- Framework: TensorFlow/Keras
- UI Framework: Streamlit

---

**Note**: This system is for educational purposes. Always verify currency authenticity through official channels for real-world applications.
