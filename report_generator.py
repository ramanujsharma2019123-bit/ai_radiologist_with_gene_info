import anthropic
import os

def generate_medical_report(prediction_result, image_path=""):
    """Generate detailed medical report using Claude AI"""
    
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY environment variable")
    
    client = anthropic.Anthropic(api_key=api_key)
    
    prompt = f"""
You are an expert radiologist assistant. Based on this X-ray AI analysis:

Diagnosis: {prediction_result['class']}
Confidence: {prediction_result['confidence']*100:.1f}%
COVID-19: {prediction_result['probabilities']['COVID-19']*100:.1f}%
Pneumonia: {prediction_result['probabilities']['Pneumonia']*100:.1f}%
Normal: {prediction_result['probabilities']['Normal']*100:.1f}%

Generate a professional medical report with:
1. FINDINGS (what was detected)
2. IMPRESSION (diagnosis summary)
3. RECOMMENDATIONS (next steps)

Keep it 300-400 words, professional tone, suitable for medical record.
"""
    
    message = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return message.content[0].text
