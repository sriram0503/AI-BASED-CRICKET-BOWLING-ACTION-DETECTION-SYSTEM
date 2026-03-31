import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
import cv2
import numpy as np
import os
import random
import json
# Remove tqdm to minimize dependencies

# ==============================
# CONFIGURATION
# ==============================
DATA_DIR = "data_reorganized" 
IMG_SIZE = 128  # Reduced for speed, sufficient for action
FRAMES_PER_VIDEO = 15 # Optimized for bowling action
OUTPUT_FILE = "precomputed_features.npz"

def preprocess_video(video_path, flip=False):
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return None
            
        frame_indices = np.linspace(0, total_frames - 1, FRAMES_PER_VIDEO).astype(int)
        
        for f_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            if flip:
                frame = cv2.flip(frame, 1)
            
            frame = frame.astype("float32") / 255.0
            frames.append(frame)

        cap.release()

        while len(frames) < FRAMES_PER_VIDEO:
            if len(frames) > 0:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype="float32"))
            
        return np.array(frames[:FRAMES_PER_VIDEO])
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return None

def main():
    # 1. Load Feature Extractor
    base_cnn = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    # Add GAP so we get a single vector per frame
    x = GlobalAveragePooling2D()(base_cnn.output)
    feature_extractor = Model(inputs=base_cnn.input, outputs=x)
    feature_extractor.trainable = False

    classes = ["fast", "leg_spin", "off_spin"]
    all_features = []
    all_labels = []
    all_metadata = [] # [original_path, label_idx, is_flipped]

    print(f"Scanning {DATA_DIR} for videos...")
    tasks = []
    for class_idx, class_name in enumerate(classes):
        class_path = os.path.join(DATA_DIR, class_name)
        if os.path.isdir(class_path):
            videos = [f for f in os.listdir(class_path) if f.endswith(('.avi', '.mp4'))]
            for v in videos:
                v_path = os.path.join(class_path, v)
                tasks.append((v_path, class_idx, False))
                tasks.append((v_path, class_idx, True)) # Flipped augmentation

    print(f"Extracting features for {len(tasks)} videos...")
    
    total_tasks = len(tasks)
    for i, (v_path, class_idx, is_flipped) in enumerate(tasks):
        if i % 10 == 0:
            print(f"Processing video {i}/{total_tasks}...")
        frames = preprocess_video(v_path, flip=is_flipped)
        if frames is not None:
            # Predict features for all frames in one batch
            # Shape of 'frames': (FRAMES_PER_VIDEO, IMG_SIZE, IMG_SIZE, 3)
            features = feature_extractor.predict(frames, verbose=0)
            # Shape of 'features': (FRAMES_PER_VIDEO, 1280)
            
            all_features.append(features)
            all_labels.append(class_idx)
            all_metadata.append([v_path, class_idx, 1 if is_flipped else 0])

    # Convert to arrays
    X = np.array(all_features) # (N, FRAMES, 1280)
    y = np.array(all_labels)   # (N,)
    
    print(f"Saving precomputed data: X={X.shape}, y={y.shape}")
    np.savez_compressed(OUTPUT_FILE, X=X, y=y, metadata=np.array(all_metadata))
    print("Pre-computation complete!")

if __name__ == "__main__":
    main()
