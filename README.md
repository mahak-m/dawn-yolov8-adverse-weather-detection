# Class-Weighted Classification Loss for Object Detection Under Adverse Weather Conditions

**CSC490 (Machine Learning for Vision) | University of Toronto**

## Overview

This project investigates whether class-weighted classification loss can improve object detection performance on underrepresented object categories in adverse weather conditions.

We use YOLOv8, a one-stage object detection model, and the DAWN (Detection in Adverse Weather Nature) dataset, which contains real-world road images captured under fog, rain, snow, and sand conditions.

The DAWN dataset exhibits significant class imbalance, with cars accounting for a large proportion of annotations while categories such as bicycles and motorcycles are underrepresented. This imbalance can affect how effectively a model detects less frequent object categories.

To address this challenge, we implement and evaluate two class-weighting strategies for YOLOv8's classification loss:

- **Inverse Square-Root Frequency Weighting**
- **Inverse Frequency Weighting**

We compare both approaches against a standard YOLOv8 baseline to investigate their effects on overall detection performance and individual object categories.

## Team

* Madeeha Khan
* Mahak Mishra
* Samaah Abdullah

## Problem

Object detection under adverse weather conditions presents several challenges. Fog, rain, snow, and sandstorms can reduce visibility, degrade image quality, and introduce occlusion, making objects more difficult to detect.

Class imbalance introduces an additional challenge. Models trained on imbalanced datasets may favour frequently occurring categories and struggle to recognize underrepresented classes.

Our research question is:

**Can class-weighted classification loss improve YOLOv8's object detection performance on underrepresented classes in the DAWN adverse-weather dataset?**

## Baseline Model

Our baseline uses pretrained YOLOv8 weights, fine-tuned on the DAWN dataset.

YOLOv8 is a one-stage object detection architecture that predicts:

- Object bounding boxes
- Predicted class labels
- Detection confidence scores

**Framework**: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

**Documentation**: [YOLOv8 Documentation](https://docs.ultralytics.com/models/yolov8/)

## Dataset

We use the DAWN (Detection in Adverse Weather Nature) dataset, which contains real-world road images captured under different adverse weather conditions.

The dataset consists of four adverse weather conditions: fog, rain, snow, and sand. It contains six annotated object categories: car, truck, bus, bicycle, motorcycle, and person. In total, the dataset includes 1,027 images and 7,845 annotated objects, with a highly imbalanced distribution across object categories.

**Dataset:** [DAWN — Detection in Adverse Weather Nature](https://www.kaggle.com/code/aaditya2002/dawn-dataset-yolov8)

## Methodology: Class-Weighted Classification Loss

We investigate whether modifying YOLOv8's classification loss can improve detection performance on underrepresented object categories.

### 1. Class Distribution Analysis
- Analyze the frequency of each object category in the training dataset.
- Identify underrepresented classes.
- Calculate class weights based on category frequencies.

### 2. Class-Weighting Strategies

We evaluate two weighting strategies:

**Inverse Square-Root Frequency Weighting**

Assigns weights inversely proportional to the square root of each class frequency. This provides a more moderate adjustment for class imbalance.

**Inverse Frequency Weighting**

Assigns weights inversely proportional to class frequency, giving greater emphasis to underrepresented categories.

Both strategies incorporate class weights into YOLOv8's classification loss during training.

### 3. Model Training

We train and compare three YOLOv8 configurations:

| Configuration | Description |
|---|---|
| Baseline YOLOv8 | Standard classification loss |
| Inverse Square-Root Weighted YOLOv8 | Classification loss with inverse square-root frequency weights |
| Inverse-Frequency Weighted YOLOv8 | Classification loss with inverse frequency weights |

The configurations use consistent dataset splits and comparable training settings to support a fair evaluation.

## Evaluation

We evaluate model performance using standard object detection metrics:

- **Precision:** Proportion of predicted detections that are correct.
- **Recall:** Proportion of ground-truth objects successfully detected.
- **mAP@50:** Mean Average Precision at an IoU threshold of 0.50.
- **mAP@50–95:** Mean Average Precision across IoU thresholds from 0.50 to 0.95.
- **Per-class AP:** Detection performance for individual object categories.

### Overall Model Comparison

The following table presents the validation results from our three trained configurations.

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Baseline YOLOv8 | 63.72% | **62.92%** | 61.23% | **39.36%** |
| Inverse Square-Root Weighted | 75.20% | 53.27% | **62.69%** | 37.32% |
| Inverse-Frequency Weighted | **78.49%** | 52.11% | 61.97% | 37.15% |

### Results and Observations

- **Highest mAP@50:** Inverse Square-Root Weighted YOLOv8 achieved 62.69%, compared with 61.23% for the baseline.
- **Highest precision:** Inverse-Frequency Weighted YOLOv8 achieved 78.49%.
- **Highest recall:** The baseline achieved 62.92%.
- **Highest mAP@50–95:** The baseline achieved 39.36%.

Overall, class weighting increased precision and produced a modest improvement in mAP@50, particularly with inverse square-root weighting. However, both weighted configurations experienced lower recall and mAP@50–95 compared with the baseline.

These findings highlight a trade-off between precision and recall. Class weighting also produced different effects across individual object categories, demonstrating that improvements for underrepresented classes are not necessarily consistent across all evaluation metrics.

## Interactive Detection Demo

We provide an interactive Gradio application that allows users to test and compare the three trained YOLOv8 configurations.

Features include:

- Upload an image for object detection.
- Select an individual model or compare all three models.
- Adjust confidence and IoU thresholds.
- View annotated detection results.
- Inspect predicted object classes, confidence scores, and bounding boxes.
- Compare validation performance across all three configurations.

The application runs inference using the selected trained model checkpoints.

**Note:** Predictions on uploaded images are qualitative demonstrations and are separate from the validation metrics reported above.


### Running the GUI Locally

1. Clone the repository:

```bash
git clone https://github.com/mahak-m/dawn-yolov8-adverse-weather-detection.git
cd dawn-yolov8-adverse-weather-detection
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the trained YOLOv8 model checkpoints are available. Update the model paths in `app/gradio_app.py` if necessary:

```python
MODELS = {
    "Baseline YOLOv8": "path/to/baseline/best.pt",
    "Inverse Square-Root Weighted YOLOv8": "path/to/weighted_sqrt/best.pt",
    "Inverse-Frequency Weighted YOLOv8": "path/to/weighted_inverse/best.pt"
}
```

4. Launch the Gradio application:

```bash
python app/gradio_app.py
```

5. Open the local URL displayed in the terminal (typically `http://127.0.0.1:7860`) to access the GUI.

**Note:** The trained model checkpoints are required to run inference. They must be downloaded or placed in the specified paths before launching the application.

### Running the GUI in Google Colab

To run the interactive GUI through Google Colab:

1. Open the project notebook in Google Colab.
2. Run **Part 9: Results** to evaluate and compare the trained models.
3. Run **Part 10: Running the GUI** to launch the Gradio application.

The application uses `share=True` to generate a public Gradio link. Open the generated `gradio.live` URL to access the interactive GUI.

**Note:** The public link remains accessible only while the Google Colab runtime and Gradio application are running.

## Repository Structure

The repository will contain the implementation of the baseline model, our proposed modifications, experiment configurations, and documentation.

```text
dawn-yolov8-adverse-weather-detection/
│
├── README.md
├── notebooks/
│   ├── yolov8_baseline_and_weighted_loss.ipynb
│
├── evaluate.py
│
├── app/
│   └── app.py
│
└── requirements.txt
```
## Technologies

- **Programming Language:** Python
- **Object Detection:** YOLOv8, Ultralytics
- **Deep Learning:** PyTorch
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Interactive Demo:** Gradio
- **Environment:** Google Colab

## Limitations

- The DAWN dataset has a limited number of images and an imbalanced class distribution.
- Performance improvements vary across object categories and evaluation metrics.
- Class weighting can introduce a precision–recall trade-off.
- Validation results may not fully represent performance on unseen real-world adverse weather images.

## Conclusion

This project evaluates two class-weighting strategies for addressing class imbalance in YOLOv8 object detection under adverse weather conditions.

Our results show that inverse square-root weighting achieves the highest overall mAP@50, while inverse-frequency weighting achieves the highest precision. However, the baseline retains the highest recall and mAP@50–95.

These findings suggest that class-weighted classification loss can influence detection performance on underrepresented categories, but its effectiveness depends on the weighting strategy and evaluation metric.
