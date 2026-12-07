# Class-Weighted Classification Loss for Object Detection in Adverse Weather using YOLOv8 and DAWN

Can class-weighted classification loss improve YOLOv8's detection of underrepresented road users (bicycles, motorcycles, buses) in adverse-weather images?

This project fine-tunes a COCO-pretrained **YOLOv8m** detector on the **DAWN** dataset and compares a standard classification loss against inverse square-root and inverse-frequency class weighting, controlled by a single tunable exponent α. Models are evaluated overall, per class, and per weather condition, across multiple random seeds.

**Summary of findings:** class weighting shifted the precision–recall balance (higher precision, lower recall) but did **not** reliably improve overall mAP or rare-class detection.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Experimental Setup](#experimental-setup)
5. [Results](#results)
6. [Key Findings](#key-findings)
7. [Limitations](#limitations)
8. [Future Work](#future-work)
9. [Getting Started](#getting-started)
10. [Interactive Demo](#interactive-demo)
11. [Repository Structure](#repository-structure)
12. [Team](#team-contributions)
13. [References](#references)

---

## Motivation

Object detectors for driver assistance and traffic monitoring must reliably detect all road users, yet performance degrades in fog, rain, snow, and sand. Adverse-weather datasets are also heavily imbalanced: in DAWN, cars make up roughly 83% of annotated objects, while bicycles and motorcycles together account for about 1%. Missing vulnerable road users such as cyclists and motorcyclists carries serious safety consequences.

Up-weighting rare classes in the classification loss is a simple, widely used remedy, but its effect is uncertain. Too little weighting may change nothing; too much may inflate false detections or hurt common classes. This project tests that trade-off empirically on a small, imbalanced adverse-weather dataset.

## Dataset

We use the [DAWN dataset](https://www.kaggle.com/datasets/shuvoalok/dawn-dataset) (Detection in Adverse Weather Nature; Kenk, 2020), obtained from Kaggle and documented on [Mendeley Data](https://doi.org/10.17632/766ygrbt8y.3).

| Property | Value |
|---|---|
| Images | 1,027 |
| Annotated objects | 7,845 |
| Weather conditions | Fog, rain, snow, sand |
| Classes | car, truck, bus, person, motorcycle, bicycle |
| Train / validation split | 821 / 206 images (~80/20) |

There is **no independent test set**; all reported metrics are computed on the validation split.

### Class distribution

| Class | Train | Val | % of all |
|---|---:|---:|---:|
| car | 5,279 | 1,175 | 82.7 |
| truck | 533 | 113 | 8.4 |
| person | 364 | 113 | 5.7 |
| bus | 128 | 33 | 2.0 |
| motorcycle | 56 | 25 | 0.9 |
| bicycle | 21 | 5 | 0.3 |
| **Total** | **6,381** | **1,464** | **100** |

The most frequent class (car) has roughly 251× as many training instances as the least frequent (bicycle).

## Method

We keep the YOLOv8m architecture unchanged and modify only the classification term of the loss. The total loss is

$$
L_{total} = \lambda_{box} L_{box} + \lambda_{cls} L_{cls} + \lambda_{dfl} L_{dfl}
$$

with the default Ultralytics gains ($\lambda_{box}=7.5$, $\lambda_{cls}=0.5$, $\lambda_{dfl}=1.5$). The bounding-box loss and Distribution Focal Loss (DFL) are untouched.

### Class-weighted BCE

Each class's binary cross-entropy term is multiplied by a class weight $w_c$:

$$
L^{w}_{cls} = -\frac{1}{S}\sum_i \sum_{c=1}^{6} w_c \left[ y_{ic}\log p_{ic} + (1-y_{ic})\log(1-p_{ic}) \right]
$$

where $S$ is the sum of target scores (the effective number of positives). Setting all $w_c = 1$ recovers the baseline exactly, so any difference between models comes from the weights alone.

### Class weights

Weights are computed once from training-set counts:

$$
w_c = \left(\frac{N}{6\,n_c}\right)^{\alpha}, \qquad N=\sum_{c=1}^{6} n_c
$$

where $n_c$ is the number of training instances of class $c$, 6 is the number of classes, and $\alpha \ge 0$ controls weighting strength. Only training labels are used.

| Configuration | α | Description |
|---|---:|---|
| Baseline | 0 | Standard classification loss |
| Inverse square-root | 0.5 | Moderate class weighting |
| Inverse frequency | 1 | Strong class weighting |

| Class | Train count | α = 0 | α = 0.5 | α = 1 |
|---|---:|---:|---:|---:|
| car | 5,279 | 1.00 | 0.45 | 0.20 |
| truck | 533 | 1.00 | 1.41 | 2.00 |
| person | 364 | 1.00 | 1.71 | 2.92 |
| bus | 128 | 1.00 | 2.88 | 8.31 |
| motorcycle | 56 | 1.00 | 4.36 | 18.99 |
| bicycle | 21 | 1.00 | 7.12 | 50.64 |

Two properties are worth noting. First, weights are **not renormalized**, so weighting also *down-weights* the most common class. Second, the spread grows quickly with α (largest-to-smallest ratio ≈ 16 at α = 0.5 versus ≈ 250 at α = 1), so bicycles receive a very strong and potentially noisy signal at α = 1. Because the weight multiplies the whole BCE term, it increases both the penalty for missing a class and the penalty for falsely predicting it; we did not isolate these two effects.

## Experimental Setup

| Parameter | Value |
|---|---|
| Model | YOLOv8m (COCO-pretrained, ~25.9M parameters) |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer / LR | Ultralytics defaults (no manual tuning) |
| Augmentation | Ultralytics defaults (mosaic, horizontal flip, color jitter) |
| Checkpoint used | `best.pt` (best validation fitness) |
| GPU | NVIDIA Tesla T4 |
| Seeds | 108, 42, 7 |

The baseline and inverse square-root configurations completed three seeds (108, 42, 7). The inverse-frequency configuration completed two (108, 42).

**Metrics:** mAP@50, mAP@50–95, precision, recall, per-class mAP@50, per-weather mAP@50, F1 at fixed confidence thresholds, and inference time.

## Results

### Overall performance (mean ± std across completed seeds)

| Metric | Baseline (α = 0) | Inv. sqrt (α = 0.5) | Inv. frequency (α = 1)* |
|---|---:|---:|---:|
| mAP@50 | **0.609** ± 0.009 | 0.595 ± 0.028 | 0.607 ± 0.032 |
| mAP@50–95 | **0.386** ± 0.004 | 0.372 ± 0.002 | 0.369 ± 0.008 |
| Precision | 0.609 ± 0.025 | **0.712** ± 0.042 | 0.700 ± 0.004 |
| Recall | **0.620** ± 0.045 | 0.518 ± 0.025 | 0.526 ± 0.026 |

\*Two seeds only. Differences in mAP@50 are small relative to the standard deviations and do not establish a reliable difference between configurations.

### Single run (seed 108)

| Metric | Baseline (α = 0) | Inv. sqrt (α = 0.5) | Inv. frequency (α = 1) |
|---|---:|---:|---:|
| mAP@50 | 0.606 | 0.625 | **0.629** |
| mAP@50–95 | **0.388** | 0.374 | 0.375 |
| Precision | 0.589 | **0.752** | 0.703 |
| Recall | **0.652** | 0.542 | 0.544 |

In this run both weighted models achieved higher mAP@50, but the improvement did not hold across seeds, and the baseline retained the best mAP@50–95.

### Rare-class performance (mAP@50)

| Class | Val instances | Baseline (α = 0) | Inv. sqrt (α = 0.5) | Inv. frequency (α = 1)* |
|---|---:|---:|---:|---:|
| Bus | 33 | 0.403 | 0.407 | 0.352 |
| Motorcycle | 25 | 0.565 | 0.523 | 0.555 |
| Bicycle | 5 | 0.366 | 0.332 | 0.464 |

\*Two seeds only.

No weighting scheme improved all rare classes. The higher bicycle mAP@50 at α = 1 should be interpreted cautiously, as the validation set contains only **five** bicycle instances.

### Performance by weather condition (mAP@50, seed 108)

| Weather | Val images | Baseline (α = 0) | Inv. sqrt (α = 0.5) | Inv. frequency (α = 1) |
|---|---:|---:|---:|---:|
| Fog | 44 | **0.846** | 0.801 | 0.825 |
| Rain | 56 | **0.754** | 0.713 | 0.660 |
| Snow | 41 | 0.715 | **0.738** | 0.677 |
| Sand | 65 | 0.483 | 0.535 | **0.559** |

No configuration was best in every condition, and sand was the hardest for all three. This analysis uses a single seed and should be confirmed across multiple runs.

### Precision–recall behavior (F1 at fixed confidence thresholds, seed 108)

| Confidence | α = 0 | α = 0.5 | α = 1 |
|---:|---:|---:|---:|
| 0.10 | 0.633 | 0.624 | 0.626 |
| 0.25 | 0.590 | 0.624 | 0.626 |
| 0.40 | 0.580 | 0.617 | 0.598 |

At low confidence the models have similar F1; at higher thresholds the weighted models score higher. This is consistent with weighting changing confidence behavior, but each model peaks at a different threshold, so a fixed threshold is not an equivalent operating point across models.

### Inference speed (Tesla T4)

| Model | Avg. time per image |
|---|---:|
| Baseline (α = 0) | 19.4 ms |
| Inverse square-root (α = 0.5) | 22.5 ms |
| Inverse frequency (α = 1) | 20.1 ms |

All configurations share the same architecture; class weights affect training only, so the timing differences likely reflect measurement variation.

## Key Findings

- The **baseline had the highest mean mAP@50 and mAP@50–95**, although its mAP@50 was close to inverse-frequency weighting.
- Class weighting **increased precision and reduced recall**, changing the precision–recall balance rather than improving overall detection.
- **Rare-class gains were inconsistent**: weighting helped some classes in some runs but not reliably across classes or seeds.
- Seed-to-seed variation was comparable to the differences between configurations, underscoring the need for repeated runs when evaluating imbalance methods on small datasets.

Overall, adjusting class weights alone was not sufficient to reliably address severe class imbalance in this small adverse-weather dataset.

## Limitations

- DAWN is small and highly imbalanced, limiting what the model can learn about rare classes.
- Rare-class validation counts are very small (5 bicycles, 25 motorcycles), making per-class metrics sensitive to individual predictions.
- There is no independent test set; all metrics and threshold analyses use the validation split and may not generalize.
- The inverse-frequency configuration completed only two seeds.
- The per-weather and F1-threshold analyses use seed 108 only.
- Weights are applied to the classification loss only; sampling, augmentation, and localization loss are unchanged.
- The separate effects of weighting on false-positive and false-negative penalties were not isolated.

## Future Work

- Larger, more balanced datasets with more rare-class examples.
- An independent test set and additional random seeds, including per-weather evaluation across seeds.
- Other imbalance-aware methods: focal loss, class-balanced loss, repeat-factor sampling, and targeted rare-class augmentation or oversampling.
- Combining loss weighting with sampling strategies.

## Getting Started

### Requirements

- Python 3.9+
- A CUDA-capable GPU is recommended for training (experiments used a Tesla T4)

```bash
git clone https://github.com/mahak-m/dawn-yolov8-adverse-weather-detection.git
cd dawn-yolov8-adverse-weather-detection
pip install -r requirements.txt
```

### Training and experiments

Open `notebooks/01_train_and_evaluate.ipynb` in Google Colab (T4 GPU recommended) and run all cells. The notebook covers data preparation, class-weight calculation, training for α ∈ {0, 0.5, 1} with seeds 108, 42, and 7, and all evaluation analyses.

### Evaluation

`evaluate.py` evaluates a trained model on the validation set. Per-seed and averaged metrics used in the report are saved in `results/`.

## Interactive Demo

The Gradio interface compares the three seed-108 checkpoints: the baseline, inverse square-root, and inverse-frequency models. Weights are included in `weights/`, so no external downloads are required.

**Features**

- Upload an adverse-weather image
- Run a single model or compare all three side by side
- Adjust confidence and IoU thresholds
- View annotated predictions, per-class detection counts, and a table of boxes with confidence scores

**Option 1: Google Colab (no setup).** Open `notebooks/02_gradio_demo.ipynb`, select a T4 GPU, and choose *Runtime → Run all*. Open the `gradio.live` link printed by the last cell and keep that cell running while you use the app; the link is only active while the notebook runs.

**Option 2: Run locally.**

```bash
python app/gradio_app.py
```

**Demo video:** [Watch on Google Drive](https://drive.google.com/file/d/1R1dQ2qkoharuuT1bJcbtY_ILXEy5dJn8/view?usp=sharing)

## Repository Structure

```text
dawn-yolov8-adverse-weather-detection/
├── app/
│   └── gradio_app.py                 # Gradio comparison interface
├── notebooks/
│   ├── 01_train_and_evaluate.ipynb   # Training and evaluation
│   └── 02_gradio_demo.ipynb          # Colab demo launcher
├── weights/
│   ├── baseline.pt                   # α = 0 (seed 108)
│   ├── weighted_sqrt.pt              # α = 0.5 (seed 108)
│   └── weighted_inverse.pt           # α = 1 (seed 108)
├── results/
│   ├── comparison_50ep_s108.csv
│   ├── matched_threshold_f1.csv
│   ├── multi_seed_summary.csv
│   └── weather_slice_evaluation.csv
├── evaluate.py
├── requirements.txt
└── README.md
```

`results/multi_seed_summary.csv` contains the mean and standard deviation of mAP@50, mAP@50–95, precision, and recall for each configuration, along with the number of completed seeds and their values.

## Team Contributions

### Samaah Abdullah
- **Data preprocessing**: converted DAWN into YOLO format, mapped the six object classes to fixed class indices, created an 821/206 training-validation split, configured image resizing and augmentation, and calculated class weights to address class imbalance.
- **Evaluation implementation**: developed evaluate.py to assess model detection performance, analyze class-level results, and determine the optimal confidence thresholds based on the best F1 scores.
- **Interactive demo**: developed a Gradio interface that allows users to upload images, run individual models or compare all three models side by side, and adjust confidence and IoU thresholds to explore detection results.

### Mahak Mishra
- **Class-weighted loss implementation:** modified the YOLOv8 classification loss (BCE term) to apply per-class weights controlled by the exponent α, leaving the box and DFL losses unchanged; cleaned up and verified the implementation.
- **Training and experiments:** ran a short 3-epoch test, then the 50-epoch seed-108 runs on a Tesla T4 (~30 min each) for the baseline (α = 0), inverse square-root (α = 0.5), and inverse-frequency (α = 1) configurations; saved checkpoints and logs to Google Drive.
- **Results:** produced the seed-108 overall metrics (mAP@50, mAP@50–95, precision, recall) and per-class metrics (mAP@50, precision, recall), exported to a CSV; identified the α = 0.5 vs. α = 1 trade-off on bus, motorcycle, and bicycle.

### Madeeha Khan
- **Evaluation and analysis:** evaluated model performance across weather conditions (fog, rain, snow, and sand) and inference speed.
- **Multi-seed analysis:** compiled results across multiple seeds using mean and standard deviation, and identified precision-recall trade-offs between weighted and unweighted models.
- **Conclusions:** interpreted the experimental results in relation to the research question, including the finding that improvements observed in seed-108 results did not consistently hold across multiple seeds.

## References

- Kenk, M. (2020). *DAWN* (Version 3) [Data set]. Mendeley Data. https://doi.org/10.17632/766ygrbt8y.3
- Jocher, G., Chaurasia, A., and Qiu, J. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
- Redmon, J., Divvala, S., Girshick, R., and Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *CVPR*.
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV*.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollár, P. (2017). Focal Loss for Dense Object Detection. *ICCV*.
- Cui, Y., Jia, M., Lin, T.-Y., Song, Y., and Belongie, S. (2019). Class-Balanced Loss Based on Effective Number of Samples. *CVPR*.
- Gupta, A., Dollár, P., and Girshick, R. (2019). LVIS: A Dataset for Large Vocabulary Instance Segmentation. *CVPR*.
- Qian, K., Zhu, S., Zhang, X., and Li, L. E. (2021). Robust Multimodal Vehicle Detection in Foggy Weather Using Complementary LiDAR and Radar Signals. *CVPR*.
