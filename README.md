# LeafCare — Automated Plant Disease Detection

This version uses the extracted Kaggle PlantVillage dataset on your computer. Folder names and counts are discovered from the actual dataset. It ignores nested directories without direct images, preserves the raw dataset and removes exact decoded-image duplicates before splitting. A full near-duplicate audit is outside this implementation.

## Windows setup in VS Code

Extract this ZIP to a **new** folder. Open that folder with VS Code (File > Open Folder). Use Terminal > New Terminal. Run the commands individually. Your existing project remains unchanged.

Check the same Python 3.11 interpreter that already runs TensorFlow:

```powershell
$env:PATH = "$env:WINDIR\System32;$env:PATH"
python -c "import tensorflow as tf; print(tf.__version__)"
```

Install additional dependencies if imports fail:

```powershell
python -m pip install -r requirements.txt
```

### 1. Data preparation

The screenshot showed Downloads/archive/PlantVillage. If your download location differs, adjust the path.

```powershell
python data/preprocess_data.py --data_dir "$env:USERPROFILE\Downloads\archive\PlantVillage"
```

The output should say PREPROCESSING COMPLETE and print the verified number of classes, images in each split and excluded duplicates/invalid images. It creates data/PlantVillage/processed, including a distribution PNG and metadata. It does not delete original images. Do not run it again into the same output folder; reuse existing processed data or specify a fresh --output path (then pass that path as --data_dir in training).

### 2. Train and fine-tune

Run one command at a time. The first EfficientNetB0 download requires internet access. For a quick first functional model:

```powershell
python models/train_model.py --model_type efficientnet_b0 --epochs 8 --fine_tune_epochs 4 --batch_size 16
```

Afterwards compare against the baseline and another transfer model:

```powershell
python models/train_model.py --model_type cnn --epochs 10 --fine_tune_epochs 0 --batch_size 16
python models/train_model.py --model_type resnet50 --epochs 8 --fine_tune_epochs 4 --batch_size 16
```

Training is compute-intensive and CPU training may take many hours. Smaller batch size reduces memory demand; a GPU-enabled environment such as Colab can speed training considerably. Do not claim a measured accuracy until training finishes. If using Colab, upload code and arrange the dataset in the Colab filesystem, then pass --data_dir to the preprocessing command. Download the resulting model folders and reports.

The preprocessing pipeline uses 224x224 RGB input, architecture-specific normalization (CNN 0–1, EfficientNet built-in scaling, ResNet ImageNet preprocessing) and training-only rotation, horizontal/vertical flips, zoom and brightness adjustment. The transfer models start with ImageNet weights, freeze the backbone during head training, then fine-tune some final layers. Checkpoints are selected by validation accuracy. The held-out test split is used for final evaluation.

Each completed model has models/trained/<architecture>/model.keras and model_metadata.json, with full evaluation output in reports/<architecture>/. For retraining, back up the existing trained model folder before using the same name.

### 3. Start LeafCare

```powershell
python -m streamlit run app/app.py
```

The browser opens the app. Select a trained model, upload a new leaf photo, click Analyse leaf, review the results and download the Grad-CAM image and prediction report. The app sorts models by validation accuracy. A confidence score is not a calibrated estimate of correctness.

### 4. Deploy

After a successful local test, prepare a repository containing app/, models/transfer_learning.py, models/__init__.py, requirements.txt and the selected architecture's models/trained/<architecture>/model.keras and model_metadata.json. The dataset and training checkpoints are not needed at inference time. Use a Streamlit-compatible hosting service, set app/app.py as the entry point, and check that model size and runtime are supported by the host. Use Git LFS or the host's supported large-file method if necessary. Cloud deployment requires access to your hosting account; verify the public link on another browser or phone. Keep any tokens out of the repository.

### 5. Submission

Include preprocessing/training/evaluation code, trained model, Streamlit app, report with real metrics, class distribution, confusion matrices, training graphs, a downloaded Grad-CAM example, hosted link and demonstration video. Record the browser upload and prediction flow, then show the actual evaluation results. The project brief requests a >90% accuracy target; report the actual held-out accuracy without inventing results. The provided dataset screenshot contains 15 visible labels; confirm the count printed by Step 1. The instructor's larger 38-class description may correspond to a different PlantVillage edition.

Dataset: https://www.kaggle.com/datasets/emmarex/plantdisease
