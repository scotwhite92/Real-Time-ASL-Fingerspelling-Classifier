import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from collections import deque, Counter
import joblib
import os
import sys
from angle_vector import get_angle_feature_vector


# --- CONFIGURATION ---
CONFIG = {
    'MODEL_PATH': 'models/asl_fingerspeller_final.tflite',
    'ENCODER_PATH': 'models/label_encoder_lstm.joblib',
    'TASK_PATH': 'models/hand_landmarker.task',
    'SEQ_LEN': 20,  # Must match the trained model
    'CONF_THRESH': 0.8,  # Minimum confidence to display a letter
    'STABILITY_FRAMES': 5,  # Frames required to "lock" a character
}


class ASLSpeller:
    """
    Real-time ASL Fingerspelling Classifier using MediaPipe and TFLite.
    Updated with Bottom-Centered UI and Text Overflow Protection.
    """

    def __init__(self):
        self._check_files()
        self._init_mediapipe()
        self._load_model()

        # State Buffers
        self.sequence_buffer = deque(maxlen=CONFIG['SEQ_LEN'])
        self.stability_buffer = deque(maxlen=CONFIG['STABILITY_FRAMES'])

        # Text State
        self.current_sentence = ""
        self.last_typed = ""
        self.timestamp_ms = 0

    def _check_files(self):
        """Verifies existence of all required model files."""
        required = [CONFIG['MODEL_PATH'], CONFIG['ENCODER_PATH'], CONFIG['TASK_PATH']]
        missing = [f for f in required if not os.path.exists(f)]
        if missing:
            print(f"❌ Error: Missing files: {missing}")
            print("Please run 'download_models.py' or check your 'models/' directory.")
            sys.exit(1)

    def _init_mediapipe(self):
        """Initializes the MediaPipe Hand Landmarker Task."""
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=CONFIG['TASK_PATH']),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def _load_model(self):
        """Loads TFLite model and Label Encoder."""
        print(f"📂 Loading AI Engine: {CONFIG['MODEL_PATH']}...")
        self.interpreter = tf.lite.Interpreter(model_path=CONFIG['MODEL_PATH'])
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.encoder = joblib.load(CONFIG['ENCODER_PATH'])
        self.classes = self.encoder.classes_

    def process_frame(self, frame_bgr):
        """
        Main pipeline:
        1. Detect Hand -> 2. Extract Features -> 3. TCN Inference -> 4. UI Overlay
        """
        # Convert to RGB for MediaPipe (but draw on BGR)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        self.timestamp_ms += 33
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)

        predicted_char = "..."
        confidence = 0.0
        color = (200, 200, 200)  # Default Gray

        if result.hand_world_landmarks:
            world_lms = result.hand_world_landmarks[0]
            screen_lms = result.hand_landmarks[0]

            self._draw_hand(frame_bgr, screen_lms)

            # --- Feature Extraction ---
            coords = np.array([[lm.x, lm.y, lm.z] for lm in world_lms])
            coords = coords - coords[0]  # Center to wrist
            coords = np.clip(coords, -10.0, 10.0)  # Safety clip

            features = get_angle_feature_vector(coords.flatten())
            self.sequence_buffer.append(features)

            # --- TCN Inference ---
            if len(self.sequence_buffer) == CONFIG['SEQ_LEN']:
                input_data = np.array([list(self.sequence_buffer)], dtype=np.float32)

                self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
                self.interpreter.invoke()

                # Handle TFLite Output Tensor Indexing
                out0 = self.interpreter.get_tensor(self.output_details[0]['index'])
                out1 = self.interpreter.get_tensor(self.output_details[1]['index'])

                if out0.shape[-1] == len(self.classes):
                    probs = out0[0]
                else:
                    probs = out1[0]

                if not np.isnan(probs).any():
                    idx = np.argmax(probs)
                    confidence = probs[idx]
                    raw_char = self.classes[idx]

                    if confidence > CONFIG['CONF_THRESH']:
                        predicted_char = raw_char
                        color = (0, 255, 0)
                        self._update_text_engine(raw_char)
                    else:
                        color = (0, 165, 255)  # Low Confidence Orange

        self._draw_ui(frame_bgr, predicted_char, confidence, color)
        return frame_bgr

    def _update_text_engine(self, char):
        """Handles the 'Typing' logic with stability checks."""
        self.stability_buffer.append(char)
        if len(self.stability_buffer) == CONFIG['STABILITY_FRAMES']:
            most_common = Counter(self.stability_buffer).most_common(1)[0][0]
            if most_common == char and most_common != self.last_typed:
                if most_common not in ["NOT_abc", "...", "No Hand"]:
                    self.current_sentence += most_common
                    self.last_typed = most_common

    def _draw_hand(self, frame, landmarks):
        """Visualizes the hand skeleton."""
        h, w, _ = frame.shape
        connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

        # Draw Bones
        for connection in connections:
            start_idx = connection.start
            end_idx = connection.end
            start = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            end = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(frame, start, end, (255, 255, 255), 2)

        # Draw Joints
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    def _draw_ui(self, frame, char, conf, color):
        """
        Draws the HUD overlay at the BOTTOM CENTER.
        Includes logic to truncate text so it never clips off-screen.
        """
        h, w, _ = frame.shape
        panel_height = 100

        # 1. Draw Background Bar (Bottom)
        cv2.rectangle(frame, (0, h - panel_height), (w, h), (20, 20, 20), -1)
        cv2.line(frame, (0, h - panel_height), (w, h - panel_height), (100, 100, 100), 2)

        # 2. Draw Live Prediction (Small text above main sentence)
        info_text = f"Live Sign: {char}  |  Confidence: {conf:.1%}"
        cv2.putText(frame, info_text, (20, h - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        # 3. Draw Sentence (Large, Centered, Auto-Truncating)
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 1.0
        thickness = 2

        # Calculate width of text
        text_size, _ = cv2.getTextSize(self.current_sentence, font, font_scale, thickness)
        text_w = text_size[0]

        # Truncate Logic: If text is wider than screen (minus padding), cut off the start
        display_text = self.current_sentence
        max_width = w - 60  # 30px padding on each side

        while text_w > max_width and len(display_text) > 0:
            display_text = display_text[1:]  # Drop first character
            text_size, _ = cv2.getTextSize(display_text, font, font_scale, thickness)
            text_w = text_size[0]

        # Calculate centered X position
        text_x = (w - text_w) // 2
        text_y = h - 25  # Slightly up from bottom edge

        cv2.putText(frame, display_text, (text_x, text_y),
                    font, font_scale, (255, 255, 255), thickness)


# --- ENTRY POINT ---
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    # 1080p Camera Setting (Optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        speller = ASLSpeller()
        print("🚀 ASL Speller Active. Press 'Q' to quit. Press 'C' to clear.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.flip(frame, 1)
            display_frame = speller.process_frame(frame)
            cv2.imshow('ASL Speller (TCN)', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key == ord('c'): speller.current_sentence = ""

    except KeyboardInterrupt:
        print("\n🛑 Exiting...")
    finally:
        cap.release()
        cv2.destroyAllWindows()