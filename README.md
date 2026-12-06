
# Class-Weighted Classification Loss for Object Detection in Adverse Weather

This project investigates whether class-weighted classification loss can improve object detection performance on underrepresented object categories in adverse weather conditions.

We use the **DAWN (Detection in Adverse Weather Nature) dataset** and a pretrained **YOLOv8m** model to compare standard classification loss against inverse square-root and inverse-frequency class weighting.

## Project Overview

Object detection models can struggle with class imbalance because frequently occurring classes dominate training. This is especially challenging in adverse weather conditions, where certain object categories may have very few annotated examples.

Our project explores whether weighting the classification loss can improve detection performance for less frequent classes without significantly reducing overall model performance.

## Dataset

We use the [DAWN dataset](https://www.kaggle.com/datasets/shuvoalok/dawn-dataset), which contains road images captured under four adverse weather conditions:

- Fog
- Rain
- Snow
- Sand

The dataset contains:
- 1,027 images
- 7,845 annotated objects
- 6 object classes: car, truck, bus, person, motorcycle, and bicycle

The dataset was split into:
- Training: 821 images
- Validation: 206 images

There is no separate independent test set.

## Methodology


We use a pretrained YOLOv8m model and modify only its classification loss to incorporate class weights.

The class weights are calculated using:

$$
w_c = \left(\frac{N}{6n_c}\right)^\alpha
$$

where:
- $N$ is the total number of training instances
- $n_c$ is the number of training instances for class $c$
- $6$ is the total number of classes
- $\alpha$ controls the strength of class weighting


We compare three configurations:

| Model | Alpha | Description |
|---|---:|---|
| Baseline | 0 | Standard classification loss |
| Inverse Square-Root | 0.5 | Moderate class weighting |
| Inverse Frequency | 1 | Stronger class weighting |

The bounding-box loss and Distribution Focal Loss (DFL) remain unchanged.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8m |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 16 |
| GPU | NVIDIA Tesla T4 |
| Evaluation | Validation set |

The baseline and inverse square-root configurations completed three random seeds (108, 42, and 7). The inverse-frequency configuration completed two random seeds (108 and 42).

## Experimental Results

### Multi-Seed Results

The following table reports the mean and standard deviation across completed training runs.

| Metric | Baseline (α=0) | Inverse Square-Root (α=0.5) | Inverse Frequency (α=1)* |
|---|---:|---:|---:|
| mAP@50 | 0.609 ± 0.009 | 0.595 ± 0.028 | 0.607 ± 0.032 |
| mAP@50–95 | 0.386 ± 0.004 | 0.372 ± 0.002 | 0.369 ± 0.008 |
| Precision | 0.609 ± 0.025 | 0.712 ± 0.042 | 0.700 ± 0.004 |
| Recall | 0.620 ± 0.045 | 0.518 ± 0.025 | 0.526 ± 0.026 |

*The inverse-frequency configuration completed two seeds, while the other configurations completed three.*

The baseline achieved the highest average mAP@50 and mAP@50–95. Both weighted configurations had higher average precision but lower average recall than the baseline.

### Multi-Seed Results CSV

The multi-seed summary results are available in `results/multi_seed_summary.csv`.

This CSV contains the mean and standard deviation for mAP@50, mAP@50–95, precision, and recall across the completed training runs for each class-weighting configuration. It also records the number of completed seeds and the corresponding seed values.



### Individual Run Results (Seed 108)

| Metric | Baseline (α=0) | Inverse Square-Root (α=0.5) | Inverse Frequency (α=1) |
|---|---:|---:|---:|
| mAP@50 | 0.606 | 0.625 | 0.629 |
| mAP@50–95 | 0.388 | 0.374 | 0.375 |
| Precision | 0.589 | 0.752 | 0.703 |
| Recall | 0.652 | 0.542 | 0.544 |

In this individual run, both weighted configurations achieved higher mAP@50 than the baseline. However, this improvement was not consistent across the multi-seed averages.

### Rare-Class Performance

We also examined performance on underrepresented classes.

| Class | Validation Instances | Baseline (α=0) | Inverse Square-Root (α=0.5) | Inverse Frequency (α=1)* |
|---|---:|---:|---:|---:|
| Bus | 33 | 0.403 | 0.407 | 0.352 |
| Motorcycle | 25 | 0.565 | 0.523 | 0.555 |
| Bicycle | 5 | 0.366 | 0.332 | 0.464 |

*Inverse-frequency results are based on two completed seeds.*

The results do not show consistent improvements across all rare classes. Although inverse-frequency weighting achieved a higher bicycle mAP@50, this result should be interpreted cautiously because the validation set contains only five bicycle instances.

### Performance Across Weather Conditions

The following results are from seed 108.

| Weather | Images | Baseline (α=0) | Inverse Square-Root (α=0.5) | Inverse Frequency (α=1) |
|---|---:|---:|---:|---:|
| Fog | 44 | 0.846 | 0.801 | 0.825 |
| Rain | 56 | 0.754 | 0.713 | 0.660 |
| Snow | 41 | 0.715 | 0.738 | 0.677 |
| Sand | 65 | 0.483 | 0.535 | 0.559 |

### Inference Speed

Inference time was measured on an NVIDIA Tesla T4 GPU.

| Model | Average Inference Time per Image |
|---|---:|
| Baseline (α=0) | 19.4 ms |
| Inverse Square-Root (α=0.5) | 22.5 ms |
| Inverse Frequency (α=1) | 20.1 ms |

## Key Findings

- The baseline achieved the highest average overall mAP@50 and mAP@50–95 across the completed runs.
- Class weighting increased average precision but reduced average recall.
- Improvements in rare-class detection were inconsistent across classes.
- The inverse-frequency configuration showed a higher bicycle mAP@50, but the validation set contained only five bicycle instances.
- Results varied across random seeds, highlighting the importance of evaluating class-weighting methods across multiple runs.

Overall, class weighting changed the precision-recall balance but did not reliably improve overall detection performance or rare-class detection.

## Limitations and Future Work

Some limitations of this project include:

- The relatively small size of the DAWN dataset.
- The limited number of validation instances for underrepresented classes.
- The absence of an independent test set.
- The inverse-frequency configuration completed only two random seeds.
- Class weighting was applied only to the classification loss.

Future work could explore:
- Focal Loss and other imbalance-aware loss functions.
- Data augmentation and oversampling for underrepresented classes.
- Larger datasets with more examples of rare object categories.
- Additional random seeds and independent test-set evaluation.
- Combining class weighting with other imbalance-handling techniques.

## Running the Project

### Training and Experiments

The training and evaluation notebook is `notebooks/01_train_and_evaluate.ipynb`. Open it in Google Colab (T4 GPU recommended) and run the cells to reproduce the experiments: data preparation, class-weight calculation, training for α ∈ {0, 0.5, 1} with seeds 108, 42, and 7, and the evaluation analyses.

### Evaluation

`evaluate.py` evaluates a trained model on the validation set. The per-seed and averaged metrics used in the report are saved in `results/` (`multiseed_results.csv` and `matched_threshold_f1.csv`).

### Running the Gradio Interface

The interface compares the three seed-108 models (baseline, inverse square-root, and inverse-frequency weighting). Their weights are included in `weights/`, so no Google Drive access is needed.

**Option 1: Colab (no setup).** Open `notebooks/02_gradio_demo.ipynb` in Colab, select a T4 GPU, and choose Runtime → Run all. Open the `gradio.live` link printed by the last cell, and keep that cell running while you use the app. The link works only while the notebook is running.

**Option 2: Locally.**

```bash
git clone https://github.com/<you>/dawn-yolov8-adverse-weather-detection.git
cd dawn-yolov8-adverse-weather-detection
pip install -r requirements.txt
python app/gradio_app.py
```

The interface allows users to:
- Upload an adverse-weather image.
- Select one model or compare all three side by side.
- Adjust the confidence and IoU thresholds.
- View annotated predictions, per-class detection counts, and a table of boxes and confidence scores.

### Demo

[Watch the demo video](https://drive.google.com/file/d/1R1dQ2qkoharuuT1bJcbtY_ILXEy5dJn8/view?usp=sharing)


## Project Structure

```text
dawn-yolov8-adverse-weather-detection/
│
├── app/
│   └── gradio_app.py
│
├── notebooks/
│   ├── 01_train_and_evaluate.ipynb
│   └── 02_gradio_demo.ipynb
│
├── weights/
│   ├── baseline.pt
│   ├── weighted_sqrt.pt
│   └── weighted_inverse.pt
│
├── results/
│   ├── comparison_50ep_s108.csv
│   └── matched_threshold_f1.csv
│   └── multi_seed_summary.csv
│   └── weather_slice_evaluation.csv
│
├── evaluate.py
├── README.md
└── requirements.txt
```

## Team Members

- Madeeha Khan
- Mahak Mishra
- Samaah Abdullah
