import google.generativeai as genai
import json

# ⚠️ PASTE YOUR API KEY HERE
genai.configure(api_key="AIzaSyBQbx19OlV8NXc0V9dUVmh0Tc8kjtzGpoU")

model = genai.GenerativeModel("gemini-2.5-flash") # Updated model name

def get_user_friendly_summary(pipeline_output):
    """
    Convert raw pipeline output -> medical-friendly explanation.
    """
    
    # We dump to string, but ensure no binary data is in pipeline_output before this
    data_str = json.dumps(pipeline_output, indent=4, default=str)

    tumor_type = pipeline_output.get("class") or pipeline_output.get("tumor_type") or "Unknown"
    size_info = pipeline_output.get("size_info", {}) or {}
    area = size_info.get("area_cm2")
    dia = size_info.get("diameter_mm")
    # Prefer grade_info; gracefully fallback to stage_info for backward compatibility
    grade_info = pipeline_output.get("grade_info") or {}
    stage_info = pipeline_output.get("stage_info") or {}
    grade_label = grade_info.get("grade_label") or stage_info.get("stage_label") or None

    prompt = (
        "Provide a concise, patient-friendly summary of findings.\n"
        f"Tumor type: {tumor_type}.\n"
        f"Estimated area: {area if area is not None else 'N/A'} cm^2.\n"
        f"Approximate diameter: {dia if dia is not None else 'N/A'} mm.\n"
        f"Grading: {grade_label if grade_label else 'N/A'}.\n"
        "Use 'Grade' terminology, not 'Stage'. "
        "Add a brief reassurance and next-step guidance."
    )

    try:
        response = model.generate_content(prompt)
        text = response.text or "Analysis summary unavailable."
        # Normalize any occurrences of 'Stage' to 'Grade'
        text = text.replace("Staging", "Grading").replace("staging", "grading").replace("Stage", "Grade").replace("stage", "grade")
        # Ensure grading is explicitly present for the user
        explicit_line = f"\n\nGrade: {grade_label if grade_label else 'N/A'}."
        return text + explicit_line
    except Exception as e:
        return f"Error getting summary: {e}"

# Standalone Test
if __name__ == "__main__":
    from full_pipeline import process_image_file
    IMAGE_FILE = "brain_mri2.jpg"
    res = process_image_file(IMAGE_FILE)
    if 'mask_display' in res: del res['mask_display'] # cleanup for test
    print(get_user_friendly_summary(res))