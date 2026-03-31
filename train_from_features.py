import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from sklearn.model_selection import train_test_split
import numpy as np
import os
import json

# ==============================
# CONFIGURATION
# ==============================
FEATURES_FILE = "precomputed_features.npz"
MODEL_SAVE_PATH = "saved_model_fast.keras" # We save to a different name first to avoid overwriting production
EPOCHS = 20 # We can afford many more since it's fast
BATCH_SIZE = 32

def main():
    if not os.path.exists(FEATURES_FILE):
        print(f"Error: {FEATURES_FILE} not found. Run extract_features.py first!")
        return

    print("Loading precomputed features...")
    data = np.load(FEATURES_FILE, allow_pickle=True)
    X = data['X']
    y = data['y']
    metadata = data['metadata']
    
    num_classes = len(np.unique(y))
    print(f"Dataset: X={X.shape}, y={y.shape}, classes={num_classes}")

    # Split into Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Convert labels to categorical
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes=num_classes)

    # Build Lightweight Model
    model = Sequential([
        Input(shape=(X.shape[1], X.shape[2])), # (15, 1280)
        
        # LSTM for temporal dynamics
        LSTM(128, return_sequences=False, dropout=0.3),
        
        # Decision Head
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), # Standard LR now that it's just LSTM
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001),
        tf.keras.callbacks.ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, mode='max')
    ]

    print("\nStarting Training...")
    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    # Save final model metrics
    val_acc = max(history.history['val_accuracy'])
    metrics = {
        "overall_accuracy": float(val_acc),
        "classes": ["fast", "leg_spin", "off_spin"],
        "model_type": "Precomputed-LSTM",
        "timestamp": tf.timestamp().numpy().tolist()
    }
    
    with open("saved_model_metrics_fast.json", "w") as f:
        json.dump(metrics, f)
        
    print(f"\nTraining Complete! Best Accuracy: {val_acc*100:.1f}%")
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
