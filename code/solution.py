import cv2
from sklearn.cluster import KMeans
import numpy as np
from typing import Dict, List, Tuple, Any
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from ultralytics import YOLO


image = cv2.imread(r"input.jpg")  ### paste the input image path 

## yolo detection results : 

h, w = image.shape[:2]
image_area = h * w

yolo_model = YOLO("yolov8n.pt")
results = yolo_model(image)

objects = []
for result in results:
    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = yolo_model.names[class_id]
        confidence = float(box.conf.item())

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        bbox_area = (x2 - x1) * (y2 - y1)

        objects.append({
            "class": class_name,
            "confidence": round(confidence, 3),
            "bbox": [x1, y1, x2, y2],
            "area_ratio": round(bbox_area / image_area, 3)
        })

objects = sorted(objects, key=lambda x: x["area_ratio"], reverse=True)  # taking the larger object as primary one 

primary_object = objects[0]["class"] if objects else None
object_count = len(objects)

yolo_results = {
    "object_count": object_count,
    "detections": objects
}

updated_detections = []
for det in yolo_results['detections']:
    updated_det = {
        'bbox': det['bbox'],
        'area_ratio': det['area_ratio']
    }
    updated_detections.append(updated_det)

yolo_results['detections'] = updated_detections


## Quality Metrics :

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
blur_score = min(laplacian_var / 500.0, 1.0)  

mean_intensity = np.mean(gray) / 255.0 

edges = cv2.Canny(gray, 50, 150)
edge_density = np.sum(edges > 0) / edges.size

quality_metrics = {
    "blur_score": blur_score,
    "lighting_score": mean_intensity,
    "edge_density": edge_density,
    "laplacian_variance": laplacian_var,
    "contrast_score": min(gray.std() / 128.0, 1.0),
    "saturation_score": np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:,:,1]) / 255.0 
}

## semantic clip embeddings :

quality_prompts = [
            "professional product photo",
            "casual snapshot", 
            "high quality image",
            "low quality image",
            "clean background",
            "cluttered background"
        ]

pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

inputs = clip_processor(
    text=quality_prompts,
    images=pil_image,
    return_tensors="pt",
    padding=True
)

with torch.no_grad():
    outputs = clip_model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)

semantic_scores = {}   # converting it to dict 
for i, prompt in enumerate(quality_prompts):
    semantic_scores[prompt.replace(" ", "_")] = float(probs[0][i])
    
## finding dominant colors : 

img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
pixels = img_rgb.reshape(-1, 3)

pixels = pixels[np.random.choice(len(pixels), size=min(50000, len(pixels)), replace=False)]

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
labels = kmeans.fit_predict(pixels)
centers = kmeans.cluster_centers_.astype(int)

unique, counts = np.unique(labels, return_counts=True)
total_pixels = pixels.shape[0]
proportions = counts / total_pixels

color_details = []
for idx, (rgb, prop) in enumerate(zip(centers, proportions)):
    rgb_tuple = tuple(int(x) for x in rgb)
    hex_code = "#{:02x}{:02x}{:02x}".format(*rgb_tuple)
    
    color_details.append({
        "color_index": idx,
        "rgb": rgb_tuple,
        "hex": hex_code,
        "proportion": round(float(prop), 4)
    })
color_details = sorted(color_details, key=lambda x: x["proportion"], reverse=True)

dominant_colours = {
    "num_colors": len(color_details),
    "colors": color_details,
    "top_color_proportion": color_details[0]["proportion"],
    "background_uniformity": (
        "high" if color_details[0]["proportion"] > 0.6 else
        "medium" if color_details[0]["proportion"] > 0.4 else
        "low"
    )
}

## defining objecto orientation using the yolo detection boundry boxes 


bounding_boxes = [det['bbox'] for det in yolo_results['detections']]

result = image.copy()
orientations = []
orientation_details = []

for idx, bbox in enumerate(bounding_boxes):
    x1, y1, x2, y2 = map(int, bbox)

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        continue
    
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    if not contours:
        continue
    
    largest_contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest_contour)
    
    angle = rect[2]
    if rect[1][0] < rect[1][1]:
        angle += 90

    orientations.append(angle)

    if abs(angle) < 15 or abs(angle - 180) < 15:
        orientation_label = "horizontal"
    elif abs(angle - 90) < 15:
        orientation_label = "vertical"
    else:
        orientation_label = "angled"

    orientation_details.append({
        "object_index": idx,
        "angle_degrees": round(float(angle), 2),
        "orientation": orientation_label
    })

    box = cv2.boxPoints(rect)
    box = np.intp(box) + np.array([x1, y1])
    cv2.drawContours(result, [box], 0, (0, 255, 0), 2)

object_orientation = {
    "object_count": len(orientation_details),
    "objects": orientation_details,
    "mean_angle": round(float(np.mean(orientations)), 2) if orientations else None,
    "angle_variance": round(float(np.var(orientations)), 2) if orientations else None,
    "orientation_consistency": (
        "consistent" if len(set(o["orientation"] for o in orientation_details)) <= 1
        else "mixed"
    )
}

## texture results : 

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

edges = cv2.Canny(gray, 50, 150)
edge_density = np.sum(edges > 0) / edges.size

if edge_density > 0.12:
    texture = "highly_textured"
elif edge_density > 0.05:
    texture = "moderately_textured"
else:
    texture = "smooth"

texture_results = {
    "edge_density": edge_density,
    "texture_hint": texture
}

# llm response  ------------------------------------------->>>>

import json
import os
from groq import Groq

from dotenv import load_dotenv
load_dotenv()  

MODEL_NAME = "llama-3.3-70b-versatile"
KEY = os.getenv("GROQ_API_KEY")

client = Groq(api_key=KEY)

signals = {
    "yolo_localization": yolo_results,           
    "quality_metrics": quality_metrics,           
    "clip_semantic_scores": semantic_scores,  
    "dominant_colours": dominant_colours,          
    "object_orientation": object_orientation,     
    "texture_results": texture_results             
}

prompt = f"""
You are evaluating an image for professional e-commerce use.

INPUT SIGNALS:
- Object bounding boxes: {yolo_results}
- Image quality metrics: {quality_metrics}
- CLIP semantic scores: {semantic_scores}
- Dominant colours: {dominant_colours}
- Object orientation: {object_orientation}
- Texture analysis: {texture_results}

TASK:
Given an image, assess whether it is suitable for use as a professional product image for an e-commerce website.
Return ONLY a single valid JSON object in your response which answer all the key questions asked in the response and make sure to return the llm_reasoning_summary
in consize and descriptive manner. Use exactly the schema below and make sure all the fields should be associated with value:

{{
  "image_quality_score": 0.0,
  "issues_detected": [],
  "detected_objects": [],
  "text_detected": [],
  "llm_reasoning_summary": "",
  "final_verdict": "",
  "confidence": 0.0
}}
"""

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[{"role": "user", "content": prompt}],
    temperature=0.1,
    max_tokens=350
)

print(response)
