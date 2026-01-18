# 🛒 Image Quality Guardrails for E-commerce

This project evaluates whether an image is suitable for professional e-commerce product usage by combining computer vision signals (YOLO, OpenCV, CLIP) with an LLM-based final judgment.

The system extracts multiple visual signals and asks an LLM to return a strict JSON decision.

## 📌 What This System Does

Given a product image, it:

- Detects objects using YOLOv8
- Measures image quality (blur, lighting, contrast, saturation)
- Uses CLIP to score semantic quality prompts
- Extracts dominant colors
- Analyzes object orientation
- Estimates texture
- Uses an LLM (Groq) to produce a final verdict in JSON

## 📂 Project Structure

```
.
├── solution.py
├── requirements.txt
├── .env.example
└── README.md
```

## 🔑 Environment Setup

### 1️⃣ Create .env file

Copy the example file:

```bash
cp .env.example .env
```

Now edit `.env` and add your Groq API key:

```
GROQ_API_KEY=your_groq_api_key_here
```

👉 You can get API key from: https://console.groq.com/

## 📦 Install Dependencies

Make sure Python 3.9 – 3.11 is installed.

Then install all required libraries:

```bash
pip install -r requirements.txt
```

### ⚠️ Windows users

If you face Torch DLL issues, install PyTorch separately from:
https://pytorch.org/get-started/locally/

## 🖼️ Set Image Path

Open `solution.py` and replace the image path with your own image:

```python
image = cv2.imread("path/to/your/image.jpg")
```

Example:

```python
image = cv2.imread("images/shoe.jpg")
```

Make sure:
- Path is correct
- Image exists
- Image is readable by OpenCV

## ▶️ Run Solution

Once everything is set up, simply run:

```bash
python solution.py
```

## 📤 Output

The system prints an LLM response containing a strict JSON object like:

```json
{
  "image_quality_score": 0.85,
  "issues_detected": ["low contrast", "low saturation"],
  "detected_objects": ["shoe"],
  "text_detected": [],
  "llm_reasoning_summary": "The image has good lighting and professional framing, but slightly low contrast and saturation.",
  "final_verdict": "Suitable for professional e-commerce use",
  "confidence": 0.9
}
```


## THANK YOU !!!
