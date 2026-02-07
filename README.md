# 🔢 Handwriting Digit Recognition

🎓 **An Introductory Machine Learning and Neural Network Project**

A learning project for understanding Machine Learning (ML) and Neural Networks. This project uses the MNIST dataset to recognize handwritten digits (0-9).

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)
![Keras](https://img.shields.io/badge/Keras-3.13-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 📋 Description

This project is a hands-on introduction to understand fundamental concepts of:

| Concept | Description |
|---------|-------------|
| **Machine Learning** | Building and training ML models |
| **Neural Network** | Neural network architecture with Dense layers |
| **Deep Learning** | Using Keras/TensorFlow framework |
| **Data Processing** | Image preprocessing and normalization |

## 🏗️ Model Architecture

```
┌─────────────────────────────────────┐
│  Input Layer: 784 neurons           │  ← 28x28 pixels (flattened)
│  (28 × 28 = 784)                    │
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│  Dense Layer: 10 neurons + ReLU     │  ← Hidden Layer 1
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│  Dense Layer: 20 neurons + ReLU     │  ← Hidden Layer 2
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│  Output Layer: 10 neurons + Softmax │  ← Digits 0-9
└─────────────────────────────────────┘
```

## 📊 Dataset

| Information | Details |
|-------------|---------|
| **Dataset** | MNIST - Handwritten digits dataset |
| **Training set** | 60,000 images |
| **Test set** | 10,000 images |
| **Image size** | 28×28 pixels (grayscale) |
| **Classes** | 10 (digits 0-9) |

## 📁 Project Structure

```
HandwritingDigitRecognition/
├── 📂 src/                          # Source code modules
│   ├── __init__.py
│   ├── data_loader.py              # Load and process MNIST data
│   ├── model.py                    # Neural Network model definition
│   ├── train.py                    # Training and evaluation
│   └── visualize.py                # Display and visualize results
├── 📄 main.py                       # Main program
├── 📓 MLab_HandwritingDetect.ipynb  # Jupyter Notebook
├── 📄 README.md                     # Project documentation
├── 📄 requirements.txt              # Python dependencies
├── 📄 LICENSE                       # MIT License
└── 📄 .gitignore                    # Git ignore file
```

## 🛠️ Installation

### System Requirements

- Python 3.10 - 3.12 (3.12 recommended)
- pip (Python package manager)

### Setup

```bash
# 1. Clone repository
git clone https://github.com/codersuyy/HandwritingDigitRecognition.git
cd HandwritingDigitRecognition

# 2. Create virtual environment
python -m venv .venv

# 3. Activate virtual environment
# Windows:
.\.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### Run the main program

```bash
python main.py
```

The program will:
1. ✅ Load MNIST dataset
2. ✅ Display sample images
3. ✅ Preprocess data
4. ✅ Build Neural Network model
5. ✅ Train model (5 epochs)
6. ✅ Evaluate on test set
7. ✅ Display prediction results

### Run Jupyter Notebook

```bash
jupyter notebook MLab_HandwritingDetect.ipynb
```

## 🎯 Training Results

| Parameter | Value |
|-----------|-------|
| **Batch size** | 100 |
| **Epochs** | 5 |
| **Optimizer** | Adam |
| **Loss function** | Categorical Crossentropy |
| **Accuracy** | ~95%+ |

## 🖼️ Demo

The program will display:
- Sample data from training set
- Loss and Accuracy charts during training
- Prediction results with confidence scores

## 📦 Dependencies

```
tensorflow>=2.10.0
keras>=3.0.0
numpy>=1.21.0
matplotlib>=3.5.0
```

## 📝 License

This project is licensed under the [MIT License](LICENSE).

## 👤 Author

- **GitHub**: [@codersuyy](https://github.com/codersuyy)

## 🙏 References

- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [Keras Documentation](https://keras.io/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)

---

⭐ **If you find this project helpful, please give it a star!**
