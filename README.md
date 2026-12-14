# Breast MRI Tumor-Region Classification

**Radiomics-based classification of breast MRI regions using machine learning.**

This project uses the [Duke Breast Cancer MRI dataset](https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/), containing 922 patients with biopsy-confirmed invasive breast cancer, to investigate the classification of:

- **Positive samples (Label 1):** Malignant tumor regions defined by radiologist-provided rectangular annotations.
- **Negative samples (Label 0):** Corresponding mirrored regions in the opposite breast, generated only for patients with `Bilateral Information = 0`.

The project implements an end-to-end pipeline for image preprocessing, radiomics feature extraction, model training, and evaluation across different MRI acquisition series.


## Pipeline Overview

The following diagram illustrates the end-to-end workflow of the project.

<p align="center">
  <img src="docs/images/pipeline_overview.png" width="65%">
</p>


## Visual Examples

### Central Slice Selection

![Comparison of first, central, and last annotated slices](docs/images/slice_num_comparison.png)

*Comparison of the first, central, and last annotated slices (slices containing lesion) from a post-contrast MRI series. The central slice is selected for radiomics feature extraction as a representative slice within the annotated range.*

### MRI Series Comparison

![Pre-contrast and post-contrast MRI series with lesion annotations](docs/images/series_comparison.png)

*Comparison of the pre-contrast and two post-contrast MRI series for the same patient and slice, with the annotated lesion region highlighted.*

### Lesion and Mirrored Masks

![Original MRI image, lesion mask, and mirrored mask](docs/images/image_and_masks.png)

*Lesion mask generated from the provided annotation coordinates and its horizontally mirrored counterpart.*


## Methodology

### 1. Image Preprocessing and ROI Construction

Tumor locations are provided as rectangular annotations specifying row and column coordinates and a range of MRI slices.

For each patient, the central slice within the annotated range is selected. Two masks are generated:

- A tumor mask based on the provided annotation.
- A mirrored mask representing the corresponding region in the opposite breast.

### 2. Radiomics Feature Extraction

Radiomics features are extracted from the masked regions using [PyRadiomics](https://pyradiomics.readthedocs.io/).

The extracted features describe image intensity distributions and texture characteristics.

### 3. Dataset Preparation

Extracted features are combined with their corresponding labels and metadata.

The data is split into training and test sets at the patient level to prevent samples from the same patient from appearing in both sets.

### 4. Model Training and Hyperparameter Optimization

Three classification algorithms are investigated:

- K-Nearest Neighbors (KNN)
- Logistic Regression
- Random Forest

Hyperparameters are optimized using GridSearchCV with StratifiedGroupKFold cross-validation, maintaining patient-level separation between training and validation folds.

### 5. Model Evaluation

The final models are evaluated on the held-out test set using multiple classification metrics.


## Results

The three classifiers (KNN, Logistic Regression, and Random Forest) were evaluated on the held-out test set across four MRI series configurations. Performance was evaluated using accuracy, precision, recall, F1-score, specificity, balanced accuracy, ROC-AUC, and PR-AUC. The table below presents F1-score and ROC-AUC for comparison.

### Model Performance

The following table summarizes F1-score and ROC-AUC for each classifier across the four MRI series configurations.

<table>
  <thead>
    <tr>
      <th rowspan="2" >MRI series</th>
      <th colspan="2" style="text-align: center;">KNN</th>
      <th colspan="2" style="text-align: center;">Logistic Regression</th>
      <th colspan="2" style="text-align: center;">Random Forest</th>
    </tr>
    <tr>
      <th>F1</th>
      <th>ROC-AUC</th>
      <th>F1</th>
      <th>ROC-AUC</th>
      <th>F1</th>
      <th>ROC-AUC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>All</td>
      <td>0.759</td>
      <td>0.696</td>
      <td>0.806</td>
      <td>0.709</td>
      <td>0.807</td>
      <td>0.747</td>
    </tr>
    <tr>
      <td>Pre-contrast</td>
      <td>0.741</td>
      <td>0.606</td>
      <td>0.802</td>
      <td>0.654</td>
      <td>0.783</td>
      <td>0.707</td>
    </tr>
    <tr>
      <td>Post-contrast 1</td>
      <td>0.763</td>
      <td>0.726</td>
      <td>0.775</td>
      <td>0.768</td>
      <td>0.816</td>
      <td>0.776</td>
    </tr>
    <tr>
      <td>Post-contrast 1 + 2</td>
      <td>0.759</td>
      <td>0.707</td>
      <td>0.765</td>
      <td>0.758</td>
      <td>0.782</td>
      <td>0.770</td>
    </tr>
  </tbody>
</table>

Random Forest achieved the strongest overall results, particularly when using post-contrast MRI series. However, classification performance varied across acquisition configurations.

### Classification Performance

Confusion matrices provide insight into correct and incorrect predictions, while ROC curves illustrate model performance across different classification thresholds.

#### K-Nearest Neighbors

<table>
  <tr>
    <td align="center">
      <b>Confusion Matrix</b><br>
      <img src="docs/figures/knn_confusion_matrix_post_1.png" width="400", height="300">
    </td>
    <td align="center">
      <b>ROC Curve</b><br>
      <img src="docs/figures/knn_roc_curve_post_1.png" width="400", height="300">
    </td>
  </tr>
</table>

#### Logistic Regression

<table>
  <tr>
    <td align="center">
      <b>Confusion Matrix</b><br>
      <img src="docs/figures/lr_confusion_matrix_post_1.png" width="400", height="300">
    </td>
    <td align="center">
      <b>ROC Curve</b><br>
      <img src="docs/figures/lr_roc_curve_post_1.png" width="400", height="300">
    </td>
  </tr>
</table>

#### Random Forest

<table>
  <tr>
    <td align="center">
      <b>Confusion Matrix</b><br>
      <img src="docs/figures/rf_confusion_matrix_post_1.png" width="400", height="300">
    </td>
    <td align="center">
      <b>ROC Curve</b><br>
      <img src="docs/figures/rf_roc_curve_post_1.png" width="400", height="300">
    </td>
  </tr>
</table>


## Limitations and Future Work

The current implementation has several limitations:

- **Rectangular ROI annotations:** Rectangular regions include surrounding tissue and do not precisely isolate tumor boundaries.
- **2D feature extraction:** Only the central annotated slice is used, so the complete 3D tumor structure is not captured.
- **Negative sample definition:** Mirrored regions are treated as non-lesion samples based on clinical bilateral information, but are not histologically confirmed normal tissue.
- **Classification performance:** The models show limited ability to distinguish the two region types, particularly in terms of specificity.

Potential future improvements include:

- Using segmentation masks to isolate tumor regions more precisely.
- Extracting radiomics features from complete 3D tumor volumes.
- Investigating alternative negative sample definitions.
- Exploring additional feature selection and classification approaches.


## Installation

### Requirements

- Python 3.10 or 3.11

### Setup

#### 1. Download the repository or clone it:

```bash
git clone https://github.com/jezte/3d-breast-mri-classification.git
cd 3d-breast-mri-classification
```

#### 2. Create and activate a virtual environment:

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

#### 3. Install the project and its dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Usage

### 1. Configuration

Before running the pipeline, update `config.yaml` with the paths to the dataset files and the desired output directories.

The configuration file also contains experiment settings.

The Duke Breast Cancer MRI dataset is not included in this repository and must be obtained separately.

### 2. Running the Pipeline

The pipeline can be executed either as a complete workflow or one stage at a time.

To run the entire pipeline:

```bash
python scripts/run_pipeline.py --stage all
```

To execute individual stages:

```bash
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage features
python scripts/run_pipeline.py --stage split
python scripts/run_pipeline.py --stage train
python scripts/run_pipeline.py --stage evaluate
```



