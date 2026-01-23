# Real-Time ASL Fingerspelling Classifier

https://github.com/user-attachments/assets/37f086e4-79a4-4af8-9e55-ed28d30dbe45



A high-performance computer vision pipeline designed to translate American Sign Language (ASL) fingerspelling into English text in real-time. This project utilizes a **Temporal Convolutional Network (TCN)** with a **Multi-Head Attention** mechanism to recognize complex gestures with high accuracy and low latency.

## 🚀 Features

* **Temporal Deep Learning:** Uses TCN-Attention architecture to capture long-range patterns across 20-frame (sliding window) gesture sequences.
* **3D Perspective Invariance:** Engineered to prioritize the 3D topology of hand landmarks, ensuring stability across diverse camera angles and hand rotations.
* **HUD Interface:** Features a real-time subtitle system with automated text-overflow management and a stability-buffer to prevent prediction flickering.



## 📂 Project Structure

```text
├── asl_speller.py          # Main real-time inference application
├── angle_vector.py         # 3D spatial feature extraction engine
├── AUTO_LABELER.py         # Automated data scouting & labeling tool
├── requirements.txt        # Project dependencies
├── models/
│   ├── asl_fingerspeller_final.tflite  # Optimized edge model
│   └── label_encoder_lstm.joblib       # Label mapping
└── hand_landmarker.task    # MediaPipe Hand Landmarker model

```

## ⚙️ Installation & Setup

1. **Clone the repository:**
```bash
git clone https://github.com/scotwhite92/Real-Time-ASL-Fingerspelling-Classifier.git
cd Real-Time-ASL-Fingerspelling-Classifier

```


2. **Set up a virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate  # MacOS/Linux

```


3. **Install dependencies:**
```bash
pip install -r requirements.txt

```


4. **Run the application:**
```bash
python asl_speller.py

```



## 🧠 Engineering Highlights

### **TCN

This project utilizes **Temporal Convolutional Networks** because they offer superior parallel processing and a stable gradient compared to traditional RNNs/LSTMs. By using dilated convolutions, the model maintains a receptive field large enough to understand the full "arc" of a gesture while remaining light enough for edge deployment.

### **3D Normalization**

To solve the "Sim-to-Real" gap, the pipeline implements **3D World Landmark Normalization**. By centering coordinates to the wrist and utilizing perspective-invariant angle vectors, the model ignores the hand's distance from the camera, focusing strictly on the sign's geometric signature.

