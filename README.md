# Interpretable Skin Cancer Diagnosis with ResNet50 and SHAP

This project implements an end-to-end research pipeline for seven-class skin-lesion classification using the HAM10000 dermoscopic image dataset. It combines a convolutional neural network based on ImageNet-pretrained ResNet50 with post-hoc SHAP explanations and three complementary assessments of explanation quality:

1. **Predictive performance:** classification metrics on a held-out test set.
2. **Explanation quality:** attribution stability under a small image transformation and concentration of attribution in the most important pixels.
3. **Clinical relevance:** overlap between high-attribution regions and lesion segmentation masks, when masks are available.

The training and explainability stages are intentionally separated. `train_resnet50_ham10000.py` trains and evaluates the classifier, while `run_pipeline.py` reuses the saved checkpoint and runs Stages 9-13 through `explainability_pipeline.py` without retraining.

## Research Objective

The objective is to evaluate whether a deep learning model can classify dermoscopic lesions accurately while producing explanations that are:

- **Interpretable:** the highlighted image regions indicate which visual areas influenced a prediction.
- **Stable:** explanations remain similar after a small rotation and brightness perturbation when the predicted class is unchanged.
- **Reliable:** attribution concentration can be compared across high-confidence/low-confidence and correct/incorrect predictions.
- **Clinically relevant:** attribution regions can be compared with lesion masks using intersection over union (IoU), if segmentation masks are supplied.

## Dataset

The project uses the [HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161), which contains dermoscopic images and metadata for seven diagnostic categories:

| Code | Diagnosis |
| --- | --- |
| `akiec` | Actinic keratoses and intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

The supplied metadata contains 10,015 image records and 7,470 unique lesion identifiers. The classes are highly imbalanced; `nv` is the majority class, while `df` and `vasc` are minority classes. The training script addresses this using inverse-frequency class weights.

Expected data layout:

```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
│   └── <image_id>.jpg
└── HAM10000_images_part_2/
    └── <image_id>.jpg
```

The explainability script also looks for optional images in `data/HAM10000_images/`. Segmentation masks are searched for in either `data/HAM10000_segmentations/` or `data/HAM10000_masks/`.

## Methodology

### 1. Metadata cleaning and image validation

The metadata is loaded with pandas. Rows are removed when they have:

- a missing `image_id` or diagnosis label (`dx`);
- a duplicate `image_id`;
- a diagnosis outside the seven expected classes; or
- no matching `.jpg` file in the configured image directories.

The metadata columns used by the pipeline are `lesion_id`, `image_id`, and `dx`. Additional demographic and acquisition fields remain available in the CSV but are not used as model inputs.

### 2. Lesion-level data splitting

The split is performed using unique `lesion_id` values rather than individual image files. This prevents multiple images of the same lesion from appearing in different partitions and reduces image-level leakage.

The configured proportions are:

- **Training:** 70%
- **Validation:** 15%
- **Test:** 15%

The split uses `random_state=42`. The current implementation is lesion-level and reproducible for the same metadata ordering, but it does not pass a class-stratification argument to `train_test_split`. Therefore, it should be described as a seeded lesion-level random split, not as a statistically stratified split.

### 3. Image preprocessing and augmentation

All images are resized to **224 x 224 pixels**, the standard spatial input size for ResNet50. ResNet50-specific `preprocess_input` normalization is applied.

Training augmentation consists of:

- rotations up to 20 degrees;
- horizontal and vertical flips;
- width and height shifts up to 10%; and
- zoom up to 15%.

Validation and test images receive preprocessing only. No augmentation is applied during evaluation.

### 4. Class-imbalance correction

Class weights are calculated with scikit-learn's `compute_class_weight(class_weight="balanced")`. These weights are supplied to both training phases so that errors on under-represented diagnostic classes contribute more strongly to the loss.

### 5. ResNet50 transfer-learning model

The classifier uses:

```text
ImageNet-pretrained ResNet50, include_top=False
    -> GlobalAveragePooling2D
    -> Dense(256, activation="relu")
    -> Dropout(0.5)
    -> Dense(7, activation="softmax")
```

The original 1,000-class ImageNet head is removed. The new head produces one probability for each HAM10000 diagnosis class.

### 6. Two-phase training

**Phase 1: classification-head training**

- ResNet50 backbone frozen
- 15 maximum epochs
- Adam learning rate: `1e-3`

**Phase 2: fine-tuning**

- only the final 30 backbone layers are unfrozen;
- earlier backbone layers remain frozen;
- 20 maximum epochs;
- Adam learning rate: `1e-5`.

Both phases use categorical cross-entropy. The callbacks are:

- `EarlyStopping` on validation loss, patience 6, restoring best weights;
- `ModelCheckpoint` on validation loss; and
- `ReduceLROnPlateau`, factor `0.5`, patience 3, minimum learning rate `1e-7`.

The best checkpoint is saved to `outputs/models/best_resnet50_ham10000.h5`.

### 7. Classification evaluation

The held-out test set is evaluated using:

- accuracy;
- weighted precision;
- weighted recall;
- weighted F1-score;
- weighted one-vs-rest ROC-AUC;
- per-class precision, recall, and F1; and
- a seven-class confusion matrix.

For each test image, the pipeline also stores the true label, predicted label, maximum softmax probability, and whether the prediction is correct. These records are written to `outputs/models/test_predictions.csv` and are used by the explainability analysis.

### 8. SHAP explainability

The explainability stage loads the saved Keras model using `shap.GradientExplainer`.

- A background set of up to 50 randomly sampled test images is used to construct the explainer.
- Up to 150 representative test images are selected.
- Selection attempts to cover each predicted class and both correct and incorrect predictions.
- A local explanation is generated for the predicted class of each selected image.
- Per-channel SHAP values are converted into a two-dimensional importance map by summing absolute values across the RGB channels:

$$I(x,y) = \sum_{c \in \{R,G,B\}} |\operatorname{SHAP}(x,y,c)|$$

The implementation includes handling for several SHAP output shapes produced by different SHAP/TensorFlow versions.

### 9. Global explanation map

The local importance maps are stacked and averaged pixel by pixel:

$$G(x,y) = \frac{1}{N}\sum_{i=1}^{N} I_i(x,y)$$

The resulting NumPy array is saved as `outputs/explainability/global_shap_map.npy`.

### 10. Clinical relevance using lesion masks

If a segmentation mask is found for an explained image, the SHAP map is thresholded at its 80th percentile. The binary attribution region is compared with the binary lesion mask using IoU:

$$\operatorname{IoU} = \frac{|A \cap M|}{|A \cup M|}$$

where $A$ is the thresholded SHAP attribution region and $M$ is the lesion mask. Results are saved to `outputs/explainability/clinical_iou_results.csv`.

The current repository does not contain a segmentation-mask directory, so this stage may report that IoU was skipped. This is an expected optional behavior, not a model-training failure.

### 11. Explanation robustness

For up to 30 representative images, the script applies:

- an 8-degree rotation with reflected borders; and
- a 1.1 brightness multiplier, clipped to the valid pixel range.

The model prediction is computed before and after transformation. Samples whose predicted class changes are excluded from the stability calculation. For the remaining samples, the original and transformed attribution vectors are compared with cosine similarity:

$$\operatorname{similarity}(a,b) = 1 - \operatorname{cosine\_distance}(a,b)$$

Results are saved to `outputs/explainability/robustness_results.csv`.

### 12. Confidence-stratified reliability

Attribution concentration is defined as the fraction of total SHAP importance contained in the top 10% of pixels:

$$C = \frac{\sum_{p \in \operatorname{Top10\%}(I)} I_p}{\sum_p I_p}$$

Each explained image is assigned to one of four groups using a confidence threshold of `0.7`:

- `high_conf_correct`
- `high_conf_incorrect`
- `low_conf_correct`
- `low_conf_incorrect`

The per-image values are saved to `outputs/explainability/confidence_reliability_results.csv`. When enough groups contain more than one observation, a Kruskal-Wallis test is printed to assess whether concentration differs across groups.

## Project Structure

```text
.
├── data/
│   ├── HAM10000_metadata.csv
│   ├── HAM10000_images_part_1/
│   └── HAM10000_images_part_2/
├── explainability_pipeline.py
├── requirements.txt
├── run_pipeline.py
├── train_resnet50_ham10000.py
└── outputs/
    ├── models/
    │   ├── best_resnet50_ham10000.h5
    │   └── test_predictions.csv
    └── explainability/
        ├── confidence_reliability_results.csv
        ├── global_shap_map.npy
        └── robustness_results.csv
```

## Installation

The commands below are written for Windows PowerShell and should be run from the project root.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The main dependencies are:

- TensorFlow/Keras for model construction and training;
- NumPy and pandas for numerical and tabular processing;
- OpenCV for image loading, resizing, and transformations;
- scikit-learn for splitting, class weighting, and evaluation metrics;
- SciPy for cosine distance and the Kruskal-Wallis test; and
- SHAP for gradient-based feature attribution.

## Running the Pipeline

### Train the model and create test predictions

```powershell
python train_resnet50_ham10000.py
```

This performs metadata cleaning, lesion-level splitting, preprocessing, class-weight calculation, two-phase training, checkpointing, and test evaluation. It creates or updates:

- `outputs/models/best_resnet50_ham10000.h5`
- `outputs/models/test_predictions.csv`

### Run explainability only

After a trained checkpoint and test predictions exist:

```powershell
python run_pipeline.py
```

This verifies that the checkpoint exists and then launches `explainability_pipeline.py`. It does not retrain the model. The explainability script may add an `image_id` column to `test_predictions.csv` when the existing file does not contain one. It reconstructs the test lesion split with the same seed and checks that the row count matches before writing the corrected file.

### Run the explainability script directly

```powershell
python explainability_pipeline.py
```

Direct execution has the same no-training behavior, but `run_pipeline.py` provides a clearer checkpoint existence check and status messages.

## Outputs and Interpretation

| File | Description |
| --- | --- |
| `best_resnet50_ham10000.h5` | Best Keras model checkpoint selected by validation loss |
| `test_predictions.csv` | Test labels, predictions, confidence, correctness, and optionally image IDs |
| `global_shap_map.npy` | Mean absolute RGB attribution map over the explained subset |
| `robustness_results.csv` | Per-image SHAP cosine similarity after perturbation |
| `confidence_reliability_results.csv` | Per-image attribution concentration and confidence/correctness group |
| `clinical_iou_results.csv` | Optional SHAP-to-lesion IoU values when masks are available |

The scripts print the final assessment to the terminal. The final assessment reports test accuracy, mean SHAP stability, mean SHAP concentration, and mean SHAP-lesion IoU when that value is available.

## Reproducibility Notes

- The lesion split, representative subset, SHAP background sample, and robustness sample use `random_state=42`.
- TensorFlow-level random seeds are not explicitly set in the current implementation. Training may therefore vary slightly across hardware, TensorFlow versions, and GPU execution modes.
- Run commands from the project root because several output and input paths are relative paths.
- The explainability stage must use the same metadata and image collection used to generate `test_predictions.csv`.
- The saved model is in legacy HDF5 format (`.h5`), so loading behavior can depend on the installed TensorFlow/Keras version.

## Limitations and Responsible Interpretation

This is an experimental research pipeline, not a clinical diagnostic system. Model predictions and SHAP values should not be interpreted as medical advice or as evidence of clinical safety.

Important methodological limitations are:

- The current split is seeded at the lesion level but is not class-stratified.
- The pipeline does not report confidence intervals, calibration curves, external validation, or subgroup performance by age, sex, or localization.
- SHAP explanations are post-hoc approximations of model behavior; highlighted pixels do not prove causal clinical reasoning.
- Robustness is tested with one fixed transformation family and a maximum of 30 explained images.
- Clinical IoU evaluation depends on external segmentation masks and is skipped when those files are absent.
- The final reliability test is exploratory and should be interpreted with its sample size and multiple-comparison limitations in mind.

## Suggested Research Reporting

For a paper, report the exact TensorFlow, Keras, SHAP, Python, and hardware versions; the number of records remaining after cleaning; the train/validation/test counts; class distributions in each split; per-class metrics; confusion matrix; ROC-AUC definition; number of SHAP samples; number of available masks; robustness sample count; and Kruskal-Wallis sample sizes and p-value. These details make the experiment auditable and prevent aggregate accuracy from hiding minority-class behavior.

## Dataset Citation

Please cite the HAM10000 dataset according to its official publication:

Tschandl, P., Rosendahl, C., and Kittler, H. “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.” *Scientific Data*, 2018. DOI: [10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).