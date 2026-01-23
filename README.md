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

### **TCN**

This project utilizes **Temporal Convolutional Networks** because they offer superior parallel processing and a stable gradient compared to traditional RNNs/LSTMs. By using dilated convolutions, the model maintains a receptive field large enough to understand the full "arc" of a gesture while remaining light enough for edge deployment.

### **3D Normalization**

To solve the "Sim-to-Real" gap, the pipeline implements **3D World Landmark Normalization**. By centering coordinates to the wrist and utilizing perspective-invariant angle vectors, the model ignores the hand's distance from the camera, focusing strictly on the sign's geometric signature.


### **Accuracy Report**

```
--- CLASSIFICATION REPORT (JAN 15th TFLITE) ---
              precision    recall  f1-score   support

           A       1.00      0.91      0.95       750
           B       1.00      0.96      0.98       750
           C       1.00      0.92      0.96       750
           D       1.00      0.95      0.97       750
           E       1.00      0.93      0.97       750
           F       1.00      1.00      1.00       750
           G       0.99      0.94      0.96       750
           H       0.94      0.96      0.95       750
           I       1.00      1.00      1.00       750
           J       1.00      0.86      0.92       750
           K       0.98      0.94      0.96       750
           L       1.00      1.00      1.00       750
           M       0.99      0.99      0.99       750
           N       0.99      0.99      0.99       750
     NOT_abc       0.00      0.00      0.00         0
           O       1.00      0.51      0.68       750
           P       1.00      0.97      0.98       750
           Q       0.98      0.95      0.96       750
           R       0.92      0.99      0.95       750
           S       1.00      0.98      0.99       750
           T       0.99      0.96      0.97       750
           U       0.98      0.74      0.84       750
           V       1.00      0.85      0.92       750
           W       1.00      1.00      1.00       750
           X       1.00      0.90      0.95       750
           Y       1.00      1.00      1.00       750
           Z       0.94      0.99      0.96       750

    accuracy                           0.93     19500
   macro avg       0.95      0.90      0.92     19500
weighted avg       0.99      0.93      0.95     19500
```
