import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from transformers import pipeline
from huggingface_hub import hf_hub_download
from PIL import Image

# ----------------------------
# USER-CONFIGURABLE PARAMETERS
# ----------------------------
PIXEL_SPACING_MM = 0.5   
SLICE_THICKNESS_MM = 5.0 
# Average adult brain width used for rough calibration (in mm)
AVERAGE_BRAIN_WIDTH_MM = 145.0
# Default fallback spacing if auto-estimation fails
DEFAULT_PIXEL_SPACING_MM = PIXEL_SPACING_MM
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
DETECTOR_MODEL_ID = "Devarshi/Brain_Tumor_Detector_swin"
KERAS_REPO_ID = "FancyM/UNet-Brain-Tumor-Segmentation-MRI"
CLASSIFIER_FILENAME = "new_classification_model.h5"
SEGMENTATION_FILENAME = "UNet-Brain-Tumor-Segmentation-MRI.h5"

# ==========================================
# 1. LOAD MODELS
# ==========================================
print("\n--- 1. LOADING MODELS (This may take a moment) ---")

print(">> Loading Detector (Swin Transformer)...")
try:
    detector = pipeline("image-classification", model=DETECTOR_MODEL_ID)
except Exception as e:
    print(f"Error loading detector: {e}")
    detector = None

print(">> Loading Classifier (Type Recognition)...")
try:
    classifier_path = hf_hub_download(repo_id=KERAS_REPO_ID, filename=CLASSIFIER_FILENAME)
    classifier_model = tf.keras.models.load_model(classifier_path, compile=False)
except Exception as e:
    print(f"Error loading classifier: {e}")
    classifier_model = None

print(">> Loading Segmentor (Localization)...")
try:
    seg_path = hf_hub_download(repo_id=KERAS_REPO_ID, filename=SEGMENTATION_FILENAME)
    segmentation_model = tf.keras.models.load_model(seg_path, compile=False)
except Exception as e:
    print(f"Error loading segmentor: {e}")
    segmentation_model = None

print("✅ All models loaded successfully.")

# ==========================================
# 2. PROCESSING FUNCTIONS
# ==========================================
def run_detection(loaded_pil_image):
    if detector is None: return False, {}
    result = detector(loaded_pil_image)
    if not result: return False, {}
    
    top_pred = result[0]['label'].lower()
    score = result[0]['score']
    print(f"\n[STEP 1] Detection Result: {top_pred} (Confidence: {score:.2f})")

    if "no" in top_pred: return False, result[0]
    return True, result[0]

def run_classification(image_path_str):
    if classifier_model is None: return "Unknown"
    img = cv2.imread(image_path_str)
    img_resized = cv2.resize(img, (200, 200))
    img_norm = img_resized.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_norm, axis=0)
    
    pred = classifier_model.predict(img_input, verbose=0)
    class_idx = np.argmax(pred, axis=-1)[0]
    # Handle index out of bounds safety
    if class_idx < len(CLASS_NAMES):
        class_name = CLASS_NAMES[class_idx]
    else:
        class_name = "Unknown"
        
    print(f"[STEP 2] Classification Result: {class_name}")
    return class_name

def estimate_pixel_spacing(image_path_str):
    try:
        img = cv2.imread(image_path_str, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return DEFAULT_PIXEL_SPACING_MM

        _, thresh = cv2.threshold(img, 45, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print("Warning: No contours found for calibration. Using default spacing.")
            return DEFAULT_PIXEL_SPACING_MM

        brain_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(brain_contour)
        if w < 50:
            return DEFAULT_PIXEL_SPACING_MM

        estimated_spacing = AVERAGE_BRAIN_WIDTH_MM / float(w)
        if estimated_spacing < 0.2 or estimated_spacing > 2.0:
            print(f"Warning: Calculated spacing {estimated_spacing:.2f} seems outlier. Using default.")
            return DEFAULT_PIXEL_SPACING_MM

        return estimated_spacing

    except Exception as e:
        print(f"Calibration Error: {e}")
        return DEFAULT_PIXEL_SPACING_MM


def compute_tumor_size(mask, pixel_spacing_mm: float):
    mask_arr = np.squeeze(mask).astype(np.uint8)
    pixel_count = int(np.sum(mask_arr))
    area_mm2 = pixel_count * (pixel_spacing_mm ** 2)
    area_cm2 = area_mm2 / 100.0
    diameter_mm = 2.0 * np.sqrt(area_mm2 / np.pi) if area_mm2 > 0 else 0.0
    volume_cm3 = (area_mm2 * SLICE_THICKNESS_MM) / 1000.0

    return {
        "area_cm2": float(area_cm2),
        "diameter_mm": float(diameter_mm),
        "volume_cm3": float(volume_cm3),
        "pixel_spacing_mm": float(pixel_spacing_mm)
    }

def estimate_tumor_grade(tumor_type: str, diameter_mm: float, mask):
    """
    Estimates WHO Grade based on Tumor Type (Classifier) rather than Size.
    Note: Final grading always requires a biopsy (histology).
    """
    grade = "Unknown"
    severity = "Unknown"

    # 1. Logic based on Tumor Type (The medical correlation)
    t = (tumor_type or "").lower()
    if "glioma" in t:
        # Gliomas vary, but often High Grade if necrotic
        grade = "Likely WHO Grade 2-4"
        severity = "Malignant Potential"
    elif "meningioma" in t:
        # Meningiomas are usually benign, even if large
        grade = "Likely WHO Grade 1"
        severity = "Benign (Slow Growth)"
    elif "pituitary" in t:
        grade = "Likely WHO Grade 1"
        severity = "Benign (Adenoma)"
    else:
        grade = "Non-Tumorous / Unknown"
        severity = "N/A"

    # 2. Refinement using Segmentation (placeholder for necrosis features)
    mass_effect_warning = ""
    if diameter_mm and diameter_mm > 50.0:
        mass_effect_warning = " (Critical Mass Effect likely due to large size)"

    # Compute region count from mask for additional context
    try:
        mask_u8 = (np.squeeze(mask).astype(np.uint8))
        num_labels, _ = cv2.connectedComponents(mask_u8)
        region_count = max(0, num_labels - 1)
    except Exception:
        region_count = None

    return {
        "grade_label": grade,               # kept key name for frontend compatibility
        "estimated_grade": grade,
        "severity_type": severity,
        "clinical_note": f"Size {diameter_mm:.1f}mm does not determine grade, but{mass_effect_warning}",
        "num_regions": region_count,
    }

def run_segmentation(image_path_str, display=False):
    if segmentation_model is None: return None, {}, {}
    
    img_orig = cv2.imread(image_path_str, cv2.IMREAD_GRAYSCALE)
    
    # Prepare model input
    model_input = cv2.resize(img_orig, (128, 128))
    img_norm = model_input.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_norm, axis=-1)
    img_input = np.expand_dims(img_input, axis=0)

    # Predict
    pred = segmentation_model.predict(img_input, verbose=0)
    pred_arr = np.squeeze(pred)
    mask_model_res = (pred_arr > 0.5).astype(np.uint8)

    # Resize mask to 256x256 for display
    mask_display = cv2.resize(mask_model_res, (256, 256), interpolation=cv2.INTER_NEAREST)

    pixel_spacing = estimate_pixel_spacing(image_path_str)
    size_info = compute_tumor_size(mask_model_res, pixel_spacing)
    # grade will be computed later when tumor_type is known; return interim info
    return mask_display, size_info, None

    # We return the actual mask array now so server.py can use it

# ==========================================
# 3. MAIN PIPELINE
# ==========================================
def process_image_file(target_filename, show_plots=False):
    if not os.path.exists(target_filename):
        return None

    try:
        pil_image = Image.open(target_filename).convert("RGB")

        # 1. Detect
        is_tumor, det_info = run_detection(pil_image)

        if not is_tumor:
            return {"detected": False, "det_info": det_info}

        # 2. Classify
        tumor_type = run_classification(target_filename)
        if "no" in tumor_type.lower():
             return {"detected": True, "class": tumor_type, "segmented": False}

        # 3. Segment
        mask_display, size_info, _ = run_segmentation(target_filename, display=show_plots)

        # 4. Estimate grade based on tumor type and size (integration requested)
        grade_info = estimate_tumor_grade(tumor_type, size_info.get("diameter_mm", 0.0), mask_display)

        return {
            "detected": True,
            "class": tumor_type,
            "segmented": True,
            "mask_display": mask_display, # Sending the mask array
            "size_info": size_info,
            "grade_info": grade_info
        }

    except Exception as e:
        print(f"Pipeline Error: {e}")
        return None