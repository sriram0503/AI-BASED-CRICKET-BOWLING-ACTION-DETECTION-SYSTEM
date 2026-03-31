from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os
import json
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

app = Flask(__name__)

# --- FEATURE EXTRACTOR ---
base_cnn_base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
gap_layer_base = GlobalAveragePooling2D()(base_cnn_base.output)
feature_extractor = Model(inputs=base_cnn_base.input, outputs=gap_layer_base)
feature_extractor.trainable = False

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Upload folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ==============================
# LOAD TRAINED KERAS MODEL
# ==============================
model_path = os.path.join(BASE_DIR, "saved_model_fast.keras")
model = None
last_loaded_time = 0

def load_actual_model():
    global model, last_loaded_time
    try:
        if os.path.exists(model_path):
            current_mtime = os.path.getmtime(model_path)
            if model is None or current_mtime > last_loaded_time:
                import tensorflow as tf
                model = tf.keras.models.load_model(model_path)
                last_loaded_time = current_mtime
                print(f"✅ Model loaded/updated successfully (mtime: {last_loaded_time})")
        else:
            print("⚠️ Model file not found. Please run training first.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

load_actual_model()

# ==============================
# FEEDBACK SYSTEM
# ==============================
FEEDBACK_DATA = {
    "Fast Bowling": {
        "tips": "Focus on your follow-through and front-leg stability. Ensure your arm is straight at the point of release.",
        "common_errors": "Collapsing front knee, falling away in the delivery stride.",
        "illegal_action_tips": "Your elbow is bending too much. Try to keep your arm locked from the shoulder and use a full vertical swing."
    },
    "Leg Spin": {
        "tips": "Focus on the wrist flick and getting good revolutions on the ball. Maintain a strong side-on position.",
        "common_errors": "Lack of shoulder rotation, inconsistent release point.",
        "illegal_action_tips": "Avoid 'pushing' the ball with a bent elbow. The spin should come from the wrist/fingers with a straight arm action."
    },
    "Off Spin": {
        "tips": "Use your index and middle fingers to grip the ball tight. Focus on the pivot of your front foot.",
        "common_errors": "Pushing the ball too much, lack of flight.",
        "illegal_action_tips": "Ensure your arm remains straight throughout the delivery arc. Focus on the 'break' coming from the fingers, not an elbow push."
    }
}

# ==============================
# MEDIAPIPE & POSE ANALYSIS
# ==============================
try:
    try:
        # Direct import of solutions for newer MediaPipe versions
        import mediapipe.python.solutions.pose as mp_pose
    except ImportError:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        
    # Test initialization
    test_pose = mp_pose.Pose(static_image_mode=True, model_complexity=0)
    test_pose.close()
    
    MEDIAPIPE_AVAILABLE = True
    print("✅ MediaPipe Pose Estimation initialized successfully.")
except Exception as e:
    import traceback
    print(f"⚠️ ERROR: MediaPipe could not be initialized: {e}")
    # traceback.print_exc()
    print("⚠️ 'Action Status' will be disabled. Only style classification will work.")
    MEDIAPIPE_AVAILABLE = False

def calculate_angle(a, b, c):
    """
    Calculates the angle at point b given points a, b, c.
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

def smooth_angles(angles_list, window_size=3):
    """
    Reduces noise in the joint tracking by averaging across frames.
    """
    if len(angles_list) < window_size:
        return angles_list
    # Simple moving average to smooth jitters in distant videos
    return np.convolve(angles_list, np.ones(window_size)/window_size, mode='valid').tolist()

def analyze_bowling_action(video_path):
    """
    Analyzes bowling action using MediaPipe Pose.
    Tracks the 'straightening' of both arms independently to catch 'chucking' in either.
    """
    if not MEDIAPIPE_AVAILABLE:
        return "Legal Delivery (Estimated)", 0.0, 0.5

    cap = cv2.VideoCapture(video_path)
    # Complexity 2 is high-accuracy for small objects/distant people (broadcast)
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5)
    
    # Create CLAHE object for joint visibility enhancement (helps in hazy/bright stadiums)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    
    r_angles = []
    l_angles = []
    frames_processed = 0
    skeleton_frames = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # PREPROCESSING: Enhance contrast to help AI see the joints in distant footage
        # We process in LAB space to only sharpen the Lightness (L) channel
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        frame_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # PRO TIP: Do not skip frames for illegal action detection as the bend is very fast
        image = cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            skeleton_frames += 1
            
            try:
                # Right Arm
                r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                
                # Left Arm
                l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                
                # Calculate angles for both arms if they are visible/engaged
                # Check for visibility/confidence if possible, but landmarks usually exist if pose is found
                r_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                l_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                
                # Only track when the arm is sufficiently engaged (e.g. above chest level)
                # This helps filter out natural arm movement during the run-up
                # REFINEMENT: Lowered to 0.05 to catch movement in distant bowlers
                if r_shoulder[1] - r_wrist[1] > 0.05: 
                    r_angles.append(r_angle)
                if l_shoulder[1] - l_wrist[1] > 0.05:
                    l_angles.append(l_angle)
                    
            except Exception:
                pass
                
        frames_processed += 1

    cap.release()
    pose.close()
    
    # Post-processing: Smooth the noise from shaky distant tracking
    fixed_r_angles = smooth_angles(r_angles)
    fixed_l_angles = smooth_angles(l_angles)

    # Analyze whichever arm shows the most significant movement sequence
    max_straightening = 0.0
    relevant_max_angle = 180.0
    
    for angles in [fixed_r_angles, fixed_l_angles]:
        if len(angles) > 8: # Need at least 8 frames for a valid delivery arc
            cur_max = max(angles)
            cur_min = min(angles)
            cur_straightening = cur_max - cur_min
            
            # The bowling arm usually sees the most "delta" in its angle
            if cur_straightening > max_straightening:
                max_straightening = cur_straightening
                relevant_max_angle = cur_max
    
    # ICC Rule: Straightening of > 15 degrees is illegal.
    if max_straightening > 15.0:
        action_status = f"Illegal Action (Chucking: {max_straightening:.1f}°)"
    elif max_straightening > 10.0:
        action_status = f"Legal Delivery (Near Limit: {max_straightening:.1f}°)"
    elif max_straightening > 0.1:
        action_status = "Legal Delivery"
    else:
        # If no movement was measured at all
        status = "Analysis Unavailable (Detection Failure)" if MEDIAPIPE_AVAILABLE else "MediaPipe Missing"
        action_status = status
        
    return action_status, max_straightening, skeleton_frames / max(1, frames_processed)
    
    return "Legal Delivery (Low Data)", 0.0, 0.0

def preprocess_video_for_model(video_path, flip=False):
    """
    Extract 30 frames for the Keras Classification Model.
    """
    IMG_SIZE = 128  # Optimized for the new high-accuracy model
    FRAMES_PER_VIDEO = 15
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_frames_to_extract = min(FRAMES_PER_VIDEO, total_frames)
    
    if num_frames_to_extract == 0:
        cap.release()
        return None

    frame_indices = np.linspace(0, total_frames - 1, num_frames_to_extract).astype(int)
    
    for f_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ret, frame = cap.read()
        if not ret: break
        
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
        
    return np.expand_dims(np.array(frames[:FRAMES_PER_VIDEO]), axis=0)


# ==============================
# ROUTES
# ==============================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"})

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No selected video"})

    video_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(video_path)

    try:
        # Load Model Metrics
        best_cat = "Fast Bowling"
        try:
            metrics_path = os.path.join(BASE_DIR, "saved_model_metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as f:
                    metrics = json.load(f)
                    best_cat = metrics.get("best_predictable", "Fast Bowling (Right)")
        except: pass

        # 1. Use MediaPipe for Action Legality (Scientific Method)
        action_status_raw, max_angle, skeleton_ratio = analyze_bowling_action(video_path)
        
        # User details from Form
        user_style = request.form.get("style", "Fast Bowling")
        
        # Ensure model is up to date if it wasn't loaded before
        global model
        if model is None:
            load_actual_model()

        # 2. Use Keras Model for Style Classification
        # The model is trained on 3 classes: fast, leg_spin, off_spin
        input_data = preprocess_video_for_model(video_path, flip=False)
        predicted_label = "Unknown"
        confidence = 0.0

        if input_data is not None and model is not None:
            styles_map = [
                "Fast Bowling",
                "Leg Spin",
                "Off Spin"
            ]
            # Convert raw frames to features before passing to LSTM
            frames = input_data[0] # Shape (15, 128, 128, 3)
            features = feature_extractor.predict(frames, verbose=0) # (15, 1280)
            features_batch = np.expand_dims(features, axis=0) # (1, 15, 1280)
            
            preds = model.predict(features_batch, verbose=0)
            class_index = np.argmax(preds[0])
            confidence = float(np.max(preds[0]))
            
            if class_index < len(styles_map):
                predicted_label = styles_map[class_index]
            else:
                predicted_label = "Unknown Style"

        # Style Validation
        user_selected_full = user_style
        is_style_correct = (user_style == predicted_label)
        
        # Get appropriate feedback
        style_feedback = FEEDBACK_DATA.get(user_style, {})
        
        if "Illegal" in action_status_raw:
            feedback = style_feedback.get("illegal_action_tips", "Ensure your arm is straight at the point of release.")
            analysis_note = f"Action detected as Illegal. Improvement needed."
        else:
            # USER RULE: If confidence is low (< 60%), mark as ILLEGAL automatically
            if confidence < 0.60 or MEDIAPIPE_AVAILABLE:
                action_status_raw = "Illegal Action (Low Confidence)"
                analysis_note = "Action detected as Illegal. (Note: AI confidence is below 60%.)"
                feedback = "Warning: The AI is struggling to classify this action, which often indicates an illegal throw."
            else:
                feedback = style_feedback.get("tips", "Focus on your line and length.")
                analysis_note = "Action is Legal."

        if not is_style_correct and predicted_label != "Unknown":
            if confidence < 0.70:
                analysis_note += f" (Note: AI is uncertain about the exact {predicted_label} style.)"
            else:
                analysis_note += f" Note: You selected {user_selected_full}, but the AI detected {predicted_label}."

        # VALIDATION: Advanced Rejection Logic for "Not Cricket"
        # We use a combination of Skeleton Detection (MediaPipe) and Model Confidence
        is_cricket = True
        rejection_reason = ""

        # MUCH STRICTER REJECTION LOGIC FOR NON-CRICKET CONTENT
        if skeleton_ratio < 0.20: # Relaxed from 0.35 to allow for distant cameras
            is_cricket = False
            rejection_reason = "No sustained human motion detected. Ensure the person is clearly visible."
        elif max_angle < 1.0 and confidence < 0.50 and MEDIAPIPE_AVAILABLE: # Only reject if AI is actually active
            is_cricket = False
            rejection_reason = "No valid bowling-arm movement detected."
        elif confidence < 0.45: # Relaxed from 0.65 to be more permissive
            is_cricket = False
            rejection_reason = "The AI is too uncertain about this action. Prediction: Not a bowling action."

        if not is_cricket:
            note = f"Rejection: {rejection_reason}."
            if not MEDIAPIPE_AVAILABLE:
                note += " (CRITICAL ERROR: MediaPipe AI library is missing/broken on this server.)"
            
            return jsonify({
                "style": "Content Rejected",
                "predicted_style": "Analysis Failure" if not MEDIAPIPE_AVAILABLE else "Not Cricket",
                "is_style_correct": False,
                "action_status": "Detection Disabled",
                "confidence": f"{confidence*100:.1f}%",
                "feedback": "MediaPipe AI is required to detect legal vs illegal actions. Please check server logs." if not MEDIAPIPE_AVAILABLE else "Please upload a clearer bowling video.",
                "analysis_note": note,
                "best_category": best_cat
            })

        # IMPROVEMENT: IPL Match Context
        # Check if the video resolution or aspect ratio suggests broadcast
        cap = cv2.VideoCapture(video_path)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        
        is_broadcast = (width >= 1280 or height >= 720) # Simple heuristic for HD broadcast
        
        if is_broadcast:
            analysis_note += " (High-quality broadcast/IPL footage detected. Analysis optimized for match conditions.)"

        return jsonify({
            "style": user_selected_full,
            "predicted_style": predicted_label,
            "is_style_correct": is_style_correct,
            "action_status": action_status_raw,
            "confidence": f"{confidence * 100:.2f}% (Straightening: {max_angle:.1f}°)",
            "feedback": feedback,
            "analysis_note": analysis_note,
            "best_category": best_cat
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)})

@app.route("/metrics")
def get_metrics():
    """
    Returns the saved model metrics for the UI dashboard.
    """
    try:
        metrics_path = os.path.join(BASE_DIR, "saved_model_metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                return jsonify(json.load(f))
        return jsonify({"overall_accuracy": 0.0, "best_predictable": "Model not trained"})
    except Exception as e:
        return jsonify({"error": str(e)})

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
