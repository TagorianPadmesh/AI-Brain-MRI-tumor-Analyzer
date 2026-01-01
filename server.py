import os
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from full_pipeline import process_image_file
from gemini_summary import get_user_friendly_summary

app = Flask(__name__, static_folder='.')
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def create_overlay_base64(original_path, mask):
    """
    Creates a red overlay on tumor mask and returns base64 string.
    Ensures mask is uint8 and contour-compatible.
    """
    img = cv2.imread(original_path)
    img = cv2.resize(img, (256, 256))

    # --- FIX: ensure mask is uint8 ---
    mask = np.array(mask)
    if mask.max() <= 1:
        mask = (mask * 255).astype(np.uint8)
    else:
        mask = mask.astype(np.uint8)

    # Heatmap
    heatmap = np.zeros_like(img)
    heatmap[:, :, 2] = mask

    overlay = cv2.addWeighted(img, 0.7, heatmap, 0.3, 0)

    # Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

    _, buffer = cv2.imencode('.jpg', overlay)
    return base64.b64encode(buffer).decode('utf-8')

# ==========================================
# 2. ROUTES
# ==========================================
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/chat', methods=['POST'])
def chat():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    filename = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filename)

    try:
        result = process_image_file(filename, show_plots=False)
        
        if not result:
            return jsonify({"summary": "Analysis failed.", "image": None})

        # Build response image
        if result.get('segmented') and 'mask_display' in result:
            response_image = create_overlay_base64(filename, result['mask_display'])
            del result['mask_display']
        else:
            response_image = encode_image_to_base64(filename)

        # Summary text
        summary_text = get_user_friendly_summary(result)

        # Optional metrics to expose to frontend
        size_info = result.get('size_info') if isinstance(result, dict) else None
        grade_info = result.get('grade_info') if isinstance(result, dict) else None
        tumor_type = result.get('class') if isinstance(result, dict) else None

        payload = {
            "summary": summary_text,
            "image": response_image,
            "size_info": size_info,
            "grade_info": grade_info,
            "tumor_type": tumor_type,
        }

        return jsonify(payload)

    except Exception as e:
        print(f"Server Error: {e}")
        return jsonify({"error": str(e)}), 500

# ==========================================
# 3. STARTUP
# ==========================================
if __name__ == '__main__':
    port = 5000
    print("\n" + "="*50)
    print(f"🚀 SERVER STARTED SUCCESSFULLY!")
    print(f"🌍 CLICK HERE TO OPEN APP: http://127.0.0.1:{port}/")
    print("="*50 + "\n")

    app.run(debug=True, use_reloader=False, port=port)
