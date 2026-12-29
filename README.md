# 🌿 LeafCare

### Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

**Individual Internship Project**  
**Developed by:** T. Shanmukha Pranay  
**Submitted to:** Vipul Sonawane, Instructor  
**Project date:** 29 December 2026

[![Live application](https://img.shields.io/badge/Live%20Application-Streamlit-216A4C)](https://leafcaredeploy-shannu.streamlit.app)
[![Held-out test accuracy](https://img.shields.io/badge/Test%20Accuracy-96.30%25-216A4C)](#model-evaluation)
[![Plant health classes](https://img.shields.io/badge/Classes-15-729B7E)](#dataset-and-data-preparation)
[![Project type](https://img.shields.io/badge/Project-Individual-64748B)](#project-author)

**[Open the live application](https://leafcaredeploy-shannu.streamlit.app)** · **[View the GitHub deployment repository](https://github.com/Shannu1711/LeafCare_Deploy)** · **[PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)**

LeafCare is a cloud-hosted computer vision application that screens leaf photographs for possible plant disease, reports the model's confidence, suggests general care actions, and uses Grad-CAM to explain which image regions influenced the classification. It supports tomato, potato, and bell pepper.

| **96.30%** | **20,624** | **15** | **0.9593** |
|:---:|:---:|:---:|:---:|
| Held-out test accuracy | Clean, unique images | Plant health categories | Macro F1-score |

The best model, **EfficientNetB0**, correctly classified **2,992 of 3,107** held-out images, surpassing the project's 90% accuracy benchmark. The deployed application uses this trained model.

![LeafCare cloud-hosted dashboard with metrics and leaf upload](docs/leafcare/cloud_dashboard.jpg)

---

## Contents

- [Project overview](#project-overview)
- [Dataset and data preparation](#dataset-and-data-preparation)
- [Methodology and model development](#methodology-and-model-development)
- [Model evaluation](#model-evaluation)
- [Application demonstration](#application-demonstration)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Training and reproducibility](#training-and-reproducibility)
- [Cloud deployment](#cloud-deployment)
- [Limitations and future scope](#limitations-and-future-scope)
- [References](#references)
- [Project author](#project-author)

## Project overview

Plant diseases can reduce crop health and productivity. Visual symptoms may be difficult to distinguish without specialist knowledge. LeafCare demonstrates how deep learning can assist with early screening and make model outputs accessible through a browser.

### Objectives

- Clean and prepare the PlantVillage leaf image dataset.
- Train a baseline CNN and evaluate transfer-learning approaches using ResNet50 and EfficientNetB0.
- Improve performance through image augmentation and fine-tuning.
- Evaluate the models using accuracy, macro precision, macro recall, macro F1-score, and confusion matrices.
- Deploy the strongest model through a Streamlit web interface.
- Provide predicted labels, confidence scores, care guidance, and explainable model-attention visualizations.

### Technology stack

| Component | Technology |
|:---|:---|
| Programming | Python |
| Deep learning | TensorFlow, Keras |
| Models | Baseline CNN, ResNet50, EfficientNetB0 |
| Image processing | Pillow, NumPy, Keras image preprocessing |
| Evaluation | scikit-learn, Matplotlib |
| Explainability | Grad-CAM |
| User interface | Streamlit |
| Deployment and version control | Streamlit Community Cloud, GitHub |

## Dataset and data preparation

**Source:** [PlantVillage — Kaggle (emmarex/plantdisease)](https://www.kaggle.com/datasets/emmarex/plantdisease)

This project uses the downloaded 15-class edition of PlantVillage, comprising healthy and affected leaf images. The broader PlantVillage collection is sometimes described as a 38-class dataset; the results here refer only to the actual 15 classes used.

| Crop | Number of categories | Included conditions |
|:---|---:|:---|
| Bell pepper | 2 | Bacterial spot, healthy |
| Potato | 3 | Early blight, late blight, healthy |
| Tomato | 10 | Bacterial spot, early blight, late blight, leaf mold, Septoria leaf spot, spider mites, target spot, yellow leaf curl virus, mosaic virus, healthy |
| **Total** | **15** | |

### Cleaning and preprocessing

- Verified image readability and dimensions; ignored extra nested directories that did not directly contain class images.
- Removed exactly matching decoded-pixel images using SHA-256 before making the splits.
- Preserved the raw dataset; resized retained images to **224 × 224 RGB**.
- Split data within each class using a fixed random seed of **42**.
- Applied architecture-specific normalization consistently in training and inference.
- Applied augmentation only to training images: rotation, horizontal and vertical flips, zoom, brightness variation, and width/height shifts.

| Dataset statistic | Count |
|:---|---:|
| Valid unique images | **20,624** |
| Exact duplicates skipped | 14 |
| Invalid images | 0 |
| Conflicting labels excluded | 0 |
| Training images | 14,430 |
| Validation images | 3,087 |
| Held-out test images | 3,107 |

![Dataset split with actual image counts](docs/leafcare/split.png)

## Methodology and model development

The following workflow describes the implemented training and deployment process.

```mermaid
flowchart TD
    A["PlantVillage leaf images"] --> B["Validate, deduplicate and resize"]
    B --> C["Train / validation / test split"]
    C --> D["Training-only augmentation"]
    D --> E["CNN, ResNet50 and EfficientNetB0"]
    E --> F["Select checkpoint by validation accuracy"]
    F --> G["Evaluate on held-out test images"]
    G --> H["Save strongest model and class metadata"]
    H --> I["Streamlit inference"]
    I --> J["Prediction, confidence, care guidance and Grad-CAM"]
```

### Model architectures

| Model | Design |
|:---|:---|
| Baseline CNN | Convolution blocks with 32, 64 and 128 filters, batch normalization and pooling; dense classification head. |
| ResNet50 | ImageNet-pretrained residual network used as a feature extractor, followed by a 15-class prediction head. |
| EfficientNetB0 | ImageNet-pretrained efficient architecture, followed by a classification head; selected for deployment. |

The transfer-learning models initially freeze the pretrained backbone, then fine-tune selected final layers while keeping batch normalization layers frozen. Global average pooling, a 128-unit dense layer, dropout and softmax output form the classification head.

### EfficientNetB0 training configuration

| Parameter | Value |
|:---|:---|
| Image size | 224 × 224 × 3 |
| Optimizer | Adam |
| Loss function | Categorical cross-entropy |
| Batch size | 16 |
| Frozen-backbone training | 4 epochs, learning rate 0.001 |
| Fine-tuning | 2 epochs, initial learning rate 0.00005 |
| Checkpoint selection | Best validation accuracy |
| Training + evaluation time | 27.26 minutes, recorded local run |

![Actual training and validation accuracy and loss over six epochs](docs/leafcare/history.png)

| Epoch | Phase | Training accuracy | Validation accuracy | Validation loss |
|---:|:---|---:|---:|---:|
| 1 | Frozen backbone | 83.23% | 90.09% | 0.3141 |
| 2 | Frozen backbone | 91.68% | 91.25% | 0.2542 |
| 3 | Frozen backbone | 93.53% | 92.58% | 0.2140 |
| 4 | Frozen backbone | 94.41% | 93.13% | 0.1942 |
| 5 | Fine-tuning | 96.34% | 95.37% | 0.1372 |
| 6 | Fine-tuning | 97.65% | 96.15% | 0.1070 |

Validation accuracy improved from **90.09%** in the first epoch to **96.15%** in the sixth. The recorded validation loss decreased from **0.3141** to **0.1070**.

## Model evaluation

All three available checkpoints were evaluated on the same **3,107 held-out test images** across 15 classes. Macro precision, recall and F1 assign equal weight to each class.

| Metric | Baseline CNN | ResNet50 | **EfficientNetB0** |
|:---|---:|---:|---:|
| Validation accuracy | 64.08% | 88.73% | **96.15%** |
| Held-out test accuracy | 64.15% | 89.28% | **96.30%** |
| Macro precision | 67.37% | 89.12% | **96.59%** |
| Macro recall | 59.07% | 89.39% | **95.46%** |
| Macro F1-score | 56.33% | 88.58% | **95.93%** |
| Correct test predictions | 1,993 | 2,774 | **2,992** |
| Incorrect test predictions | 1,114 | 333 | **115** |

![Comparison of held-out model accuracy and the 90 percent target](docs/leafcare/accuracy.png)

**Result:** EfficientNetB0 exceeded the 90% target by **6.30 percentage points**, with 115 incorrect test predictions and 2,992 correct predictions.

> **Training status:** The CNN and ResNet50 training runs were interrupted by memory constraints during the second epoch. Their reported results are from recovered first-epoch checkpoints; ResNet50 fine-tuning was not completed. EfficientNetB0 completed all six epochs. These results compare the available checkpoints, not equally trained architectures.

### EfficientNetB0 confusion matrix

![EfficientNetB0 confusion matrix, 15 classes and 3107 test images](docs/leafcare/efficientnet_b0_cm.png)

The diagonal contains the correct predictions. The largest off-diagonal confusion involved tomato Septoria leaf spot being predicted as tomato target spot (12 images). The model achieved a macro F1-score of **0.9593**. Class-level evaluation also identifies areas for improvement, including tomato target spot (F1 approximately 0.892).

<details>
<summary><strong>Expand the complete class-level results</strong></summary>

| Leaf health category | Test images | Precision | Recall | F1-score |
|:---|---:|---:|---:|---:|
| Bell pepper bacterial spot | 151 | 0.981 | 1.000 | 0.990 |
| Bell pepper healthy | 223 | 1.000 | 0.987 | 0.993 |
| Potato early blight | 150 | 1.000 | 0.980 | 0.990 |
| Potato late blight | 150 | 0.986 | 0.953 | 0.969 |
| Potato healthy | 24 | 0.957 | 0.917 | 0.936 |
| Tomato bacterial spot | 320 | 0.972 | 0.978 | 0.975 |
| Tomato early blight | 150 | 0.985 | 0.853 | 0.914 |
| Tomato late blight | 286 | 0.955 | 0.976 | 0.965 |
| Tomato leaf mold | 144 | 0.972 | 0.965 | 0.969 |
| Tomato Septoria leaf spot | 267 | 0.969 | 0.944 | 0.956 |
| Tomato spider mites (two-spotted spider mite) | 252 | 0.890 | 0.964 | 0.926 |
| Tomato target spot | 212 | 0.838 | 0.953 | 0.892 |
| Tomato yellow leaf curl virus | 482 | 1.000 | 0.967 | 0.983 |
| Tomato mosaic virus | 57 | 1.000 | 0.895 | 0.944 |
| Tomato healthy | 239 | 0.983 | 0.987 | 0.985 |

</details>

<details>
<summary><strong>Expand the recovered CNN and ResNet50 confusion matrices</strong></summary>

#### ResNet50 — 89.28% held-out test accuracy

![ResNet50 confusion matrix from recovered checkpoint](docs/leafcare/resnet50_cm.png)

#### CNN — 64.15% held-out test accuracy

![Baseline CNN confusion matrix from recovered checkpoint](docs/leafcare/cnn_cm.png)

</details>

### Inference performance

The recorded EfficientNetB0 batched test inference averaged approximately **17.47 ms per image**. This is a test-processing measurement, not the end-to-end browser response time. The cloud demonstration below recorded 643 ms of model inference for a particular upload.

## Application demonstration

### Main features

- Upload a JPG, JPEG or PNG of a supported plant leaf.
- View the predicted plant health category and model confidence.
- Review ranked alternative predictions and use an adjustable confidence threshold.
- Receive general care guidance and a reminder to confirm suspected disease before treatment.
- Inspect Grad-CAM model attention.
- Download the Grad-CAM overlay and a JSON prediction report.

### Example cloud prediction

A demonstration upload produced a **tomato mosaic virus** prediction, **99.9% model confidence**, and **643 ms** reported model inference time.

![Genuine cloud application screenshot with model confidence and care guidance](docs/leafcare/cloud_result.jpg)

The confidence value describes the model's score for that particular photograph; it is not independent proof of correct diagnosis.

### Explainable AI with Grad-CAM

| Uploaded leaf | Grad-CAM attention overlay |
|:---:|:---:|
| ![Uploaded leaf](docs/leafcare/leaf_original.jpg) | ![Grad-CAM overlay](docs/leafcare/leaf_gradcam.jpg) |

Gradient-weighted class activation mapping (Grad-CAM) uses gradients of the predicted class score to visualize spatial regions with greater positive influence on the classification. The highlighted regions represent model attention, not verified disease lesions or a definitive biological diagnosis.

## Repository structure

The public deployment repository contains the files needed to run inference with EfficientNetB0. Training scripts, other models and dataset preparation remain part of the separate full internship project.

### Deployment repository

```text
LeafCare_Deploy/
├── .streamlit/
│   └── config.toml
├── app/
│   └── app.py
├── models/
│   ├── __init__.py
│   ├── transfer_learning.py
│   └── trained/
│       └── efficientnet_b0/
│           ├── model.keras
│           └── model_metadata.json
├── docs/
│   └── leafcare/                 # README figures and demonstration screenshots
├── .gitattributes
├── requirements.txt
└── README.md
```

The README asset folder is included in this documentation package. Copy it into the repository alongside this file to display the figures.

### Full project (local training and evaluation)

```text
LeafCare_Project/
├── .streamlit/config.toml
├── app/app.py
├── data/
│   ├── preprocess_data.py
│   └── PlantVillage/processed/    # Generated locally; not part of cloud deployment
├── models/
│   ├── train_model.py
│   ├── transfer_learning.py
│   ├── recover_models.py
│   └── trained/                   # CNN, ResNet50 and EfficientNetB0 artifacts
├── reports/                       # Evaluation JSON, matrices, plots, training history
├── requirements.txt
└── README.md
```

## Installation and usage

### Run the deployed model locally

Use Python 3.11 (the version used in the successful local project environment). The public deployment repository includes the trained EfficientNetB0 model and metadata, so retraining or downloading the dataset is not necessary for inference.

1. Clone the repository or download it using GitHub's **Code → Download ZIP** option.

   ```powershell
   git clone https://github.com/Shannu1711/LeafCare_Deploy.git
   cd LeafCare_Deploy
   ```

2. Open a terminal in the repository root and install the dependencies.

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the Streamlit app.

   ```powershell
   python -m streamlit run app/app.py
   ```

4. Open the local URL shown in the terminal, typically `http://localhost:8501`.
5. Upload a leaf photograph and click **Analyse leaf**. Review the model result and its care guidance.

If the saved model does not appear, confirm that the model and metadata paths in the deployment tree both exist and that the command is being run from the repository root.

## Training and reproducibility

The following commands are for the **full local internship project**, not the inference-only deployment repository.

### 1. Prepare the dataset

Download and extract the Kaggle PlantVillage dataset. In Windows PowerShell, from the full project root:

```powershell
python data/preprocess_data.py --data_dir "$env:USERPROFILE\Downloads\archive\PlantVillage"
```

Adjust the path to your dataset location. The preprocessing script generates `data/PlantVillage/processed/` with the train, validation and test images and dataset metadata. Reuse the existing processed directory if it has already been created.

### 2. Train the best-performing model

The following is the configuration used in the completed EfficientNetB0 run.

```powershell
python models/train_model.py --model_type efficientnet_b0 --epochs 4 --fine_tune_epochs 2 --batch_size 16
```

For new comparison experiments, example configurations are:

```powershell
python models/train_model.py --model_type cnn --epochs 4 --fine_tune_epochs 0 --batch_size 4
python models/train_model.py --model_type resnet50 --epochs 4 --fine_tune_epochs 2 --batch_size 4
```

These comparison commands are suggested retraining configurations, not the exact interrupted training runs. Training requires sufficient RAM; a GPU-enabled environment can help. A smaller batch size may reduce memory pressure. Back up existing model outputs and reports before retraining; the training script refuses to overwrite an existing final model.

For a run that stopped early but left a valid head checkpoint and has no final model or metadata, the local recovery script can evaluate the saved checkpoint:

```powershell
python models/recover_models.py --model_type resnet50 --batch_size 4
```

Recovery preserves and evaluates the saved checkpoint; it does not perform additional training or overwrite final outputs.

### 3. Review evaluation artifacts

Successful evaluation creates the following artifacts in `reports/<architecture>/`:

- `metrics.json` — model-level evaluation metrics
- `classification_report.json` — per-class precision, recall, F1 and support
- `confusion_matrix.csv` and `confusion_matrix.png` — actual test counts and visual matrix
- `training_history.json` and `training_history.png` — training trends for the completed EfficientNetB0 run

Model inference uses the saved `model.keras` and `model_metadata.json` files together.

## Cloud deployment

LeafCare was deployed to Streamlit Community Cloud using the public GitHub deployment repository.

- **Repository:** [Shannu1711/LeafCare_Deploy](https://github.com/Shannu1711/LeafCare_Deploy)
- **Branch:** `main`
- **Application entry point:** `app/app.py`
- **Hosted application:** [leafcaredeploy-shannu.streamlit.app](https://leafcaredeploy-shannu.streamlit.app)

The deployment uses the EfficientNetB0 model, saved class metadata, model preprocessing functions, Streamlit configuration and Python dependencies. Full training data and training checkpoints are intentionally not required by the deployed application.

## Limitations and future scope

### Limitations

- The trained model covers only the 15 known classes from three crops.
- Accuracy was measured on the prepared dataset's fixed held-out split; performance in untested field conditions or on unknown species may differ.
- Exact duplicates were removed, but near-duplicate and field-level leakage was not fully audited.
- The CNN and ResNet50 results are based on interrupted training.
- Confidence scores are not calibrated certainty, and Grad-CAM is not confirmed lesion segmentation.
- Recommended care actions are general educational guidance and should be confirmed by an agricultural expert.

### Future improvements

- Add diverse field and mobile-camera images and expand crop/disease coverage.
- Complete controlled CNN and ResNet50 training on GPU and compare matched training budgets.
- Improve the lower-performing disease classes with balanced additional data.
- Calibrate confidence and add out-of-distribution image detection.
- Benchmark latency and reliability under real-world usage.

## Conclusion

LeafCare demonstrates a complete deep-learning project lifecycle: dataset cleaning, image preprocessing and augmentation, baseline and transfer-learning models, evaluation, model persistence, explainable AI and cloud deployment. EfficientNetB0 achieved **96.30% held-out test accuracy** and **0.9593 macro F1**, exceeding the target. The working application gives users a browser-based interface for possible disease screening.

The detailed internship report provides the full experimental evaluation, figures, deployment screenshots and limitations.

## References

1. [Emmarex — PlantVillage dataset, Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease).
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419). *Frontiers in Plant Science*, 7, 1419.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). CVPR.
4. Tan, M., & Le, Q. V. (2019). [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://proceedings.mlr.press/v97/tan19a.html). ICML.
5. Selvaraju, R. R., et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html). ICCV.
6. [Streamlit — Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Project author

**T. Shanmukha Pranay**  
Individual Internship Project · December 2026  
GitHub: [Shannu1711](https://github.com/Shannu1711)

Submitted to **Vipul Sonawane**, Instructor.

---

*LeafCare is an educational plant-health screening tool, not a substitute for expert diagnosis.*
