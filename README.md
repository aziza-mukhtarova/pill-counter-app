# 💊 Pill Counter App

An AI-powered application that detects and counts pills from images using a **custom-trained YOLOv11 model**.  
Built with **Streamlit** for an interactive interface and trained on a **custom dataset labeled in Roboflow**.

---

## 🚀 Features

- Detects and counts pills in images  
- Custom YOLOv11 model trained on self-labeled dataset  
- Interactive Streamlit interface for real-time detection  
- Supports image upload and visualization of predictions  

---

## 🧠 Model Details

- **Model:** YOLOv11m  
- **Dataset size:** - Original labeled images: 450
                      After augmentation: 3627
- **Training platform:** Google Colab  
- **Labeling tool:** Roboflow
  
### 📊 Evaluation Metrics (final epoch)

| Metric                 | Value     |
|------------------------|----------|
| Precision              | 0.99311  |
| Recall                 | 0.99534  |
| mAP@0.5                | 0.99274  |
| mAP@0.5:0.95           | 0.87728  |
| Train Box Loss          | 0.70297  |
| Train Class Loss        | 0.38885  |
| Train DFL Loss          | 0.91471  |
| Validation Box Loss     | 0.48078  |
| Validation Class Loss   | 0.33091  |
| Validation DFL Loss     | 0.84776  |
---



