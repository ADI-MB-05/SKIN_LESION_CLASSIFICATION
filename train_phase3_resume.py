"""
Interpretable Skin Cancer Diagnosis — CNN Training Script
============================================================
Architecture : Modified ResNet50 (ImageNet-pretrained, transfer learning)
Dataset      : HAM10000 (7-class dermoscopic lesion classification)
Framework    : TensorFlow / Keras

This script covers Methodology Stages 1-8:
  1. Dataset loading
  2. Data quality checks (duplicates, label consistency, leakage prevention)
  3. Preprocessing (resize, normalize)
  4. Class-imbalance handling (class weights + focal loss)
  5. Stratified, leakage-safe train/val/test split
  6. Modified ResNet50 model construction (transfer learning, enriched head)
  7. Progressive 3-phase training (head -> partial fine-tune -> full fine-tune)
     with mixup augmentation, cosine-decay LR, early stopping + checkpointing
  8. Classification evaluation (accuracy, precision, recall, F1, AUC,
     confusion matrix), using test-time augmentation (TTA)

SHAP explainability (Stage 9 onward) is handled in a separate script
(shap_explain.py) that loads the best model saved by this script.

--------------------------------------------------------------------------
WHAT CHANGED VS. THE BASELINE SCRIPT, AND WHY
--------------------------------------------------------------------------
The baseline (plain transfer-learning ResNet50, frozen backbone -> unfreeze
last 80 layers, categorical cross-entropy + class_weight only) reflects
"vanilla ResNet50" results in the literature, which top out well below the
~92-93% numbers reported by papers that use a *modified* ResNet50. Those
papers typically combine several of the following, which is what this
version adds:

  1. Focal loss (with class-balanced alpha) instead of plain weighted CE.
     Focal loss down-weights easy/majority examples (mostly "nv") and
     concentrates gradient on hard/minority examples (mostly "mel", "df",
     "vasc", "akiec") more aggressively than class_weight alone.
  2. A richer classification head: GlobalAveragePooling2D concatenated
     with GlobalMaxPooling2D (captures both "average lesion texture" and
     "most salient lesion region"), extra BatchNorm/Dense layers, and L2
     regularization to control overfitting from the bigger head.
  3. Three-phase progressive fine-tuning (head-only -> partial backbone ->
     full backbone) with cosine-decay learning rates per phase, instead of
     a single frozen -> "last 80 layers" jump. This lets the network adapt
     low-level ImageNet filters to dermoscopic textures/colors gradually,
     which is where a lot of the reported accuracy gain comes from.
  4. Mixup augmentation on top of the existing geometric augmentation.
  5. Label smoothing folded into the loss.
  6. Test-time augmentation (TTA) at evaluation time: predictions are
     averaged over several augmented views of each test image instead of
     a single forward pass, which typically adds 1-3 points of accuracy
     and produces better-calibrated confidence scores (useful for your
     downstream SHAP confidence-stratified analysis).

IMPORTANT / HONEST CAVEAT: no code change can *guarantee* a specific
accuracy number without being run against your actual data — results
depend heavily on image quality, how clean HAM10000_metadata.csv is,
training time/hardware, and some hyperparameter tuning on your side
(EPOCHS_*, LEARNING_RATE_*, FOCAL_GAMMA, MIXUP_ALPHA below are reasonable
starting points, not guaranteed-optimal values). These are the techniques
the ~92-93% "modified ResNet50" papers report using; getting there in
practice will likely still take a bit of iteration.

All variable names, the checkpoint_path convention, MODEL_OUT_DIR,
CLASS_NAMES, and the test_predictions.csv column names are UNCHANGED so
shap_explain.py keeps working without modification. New names introduced
below (FOCAL_GAMMA, FOCAL_ALPHA, MIXUP_ALPHA, EPOCHS_FINE2,
LEARNING_RATE_FINE2, USE_MIXUP, USE_TTA, TTA_STEPS) are additive only.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, GlobalMaxPooling2D, Concatenate,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
IMG_SIZE      = (256, 256)     # ResNet50's standard input size changed to 256x256 for better feature extraction on dermoscopic images
BATCH_SIZE    = 8
EPOCHS_HEAD   = 20             # Phase 1: training the new head only (backbone frozen)
EPOCHS_FINE   = 40             # Phase 2: fine-tuning with top backbone layers unfrozen
EPOCHS_FINE2  = 30             # Phase 3 (NEW): fine-tuning with the full backbone unfrozen, very low LR
LEARNING_RATE_HEAD  = 3e-4
LEARNING_RATE_FINE  = 1e-5      # smaller LR for fine-tuning, avoids destroying pretrained weights
LEARNING_RATE_FINE2 = 2e-6      # NEW: even smaller LR once the whole backbone is unfrozen
NUM_CLASSES   = 7
CLASS_NAMES   = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# --- NEW: loss / augmentation hyperparameters -------------------------------
FOCAL_GAMMA  = 2.0     # focusing parameter: higher = more focus on hard examples
LABEL_SMOOTHING = 0.1
USE_MIXUP    = True
MIXUP_ALPHA  = 0.2
USE_TTA      = True
TTA_STEPS    = 5       # number of augmented passes averaged at evaluation time

BASE_DIR = "/home/mb/HAM10000"

DATA_DIRS = [
    os.path.join(BASE_DIR, "HAM10000_images_part_1"),
    os.path.join(BASE_DIR, "HAM10000_images_part_2"),
]

METADATA_CSV = os.path.join(BASE_DIR, "HAM10000_metadata.csv")
MODEL_OUT_DIR = "outputs/models"
os.makedirs(MODEL_OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. DATA LOADING + QUALITY CHECKS + LEAKAGE-SAFE SPLITTING
# ---------------------------------------------------------------------------
def load_and_clean_metadata(csv_path):
    """
    Loads the HAM10000 metadata CSV and performs basic quality checks:
      - drops rows with missing image IDs or labels
      - drops exact duplicate rows
      - verifies every label is one of the expected 7 classes
    """
    df = pd.read_csv(csv_path)

    before = len(df)
    df = df.dropna(subset=["image_id", "dx"])          # dx = diagnosis label column
    df = df.drop_duplicates(subset=["image_id"])
    df = df[df["dx"].isin(CLASS_NAMES)]
    after = len(df)
    print(f"[Data Quality] Removed {before - after} invalid/duplicate rows. "
          f"{after} valid records remain.")

    def find_image_path(image_id):
        for data_dir in DATA_DIRS:
            image_path = os.path.join(data_dir, f"{image_id}.jpg")
            if os.path.exists(image_path):
                return image_path
        return None

    df["image_path"] = df["image_id"].apply(find_image_path)
    df = df[df["image_path"].notna()]      # drop rows whose image file is missing
    print(f"[Data Quality] {len(df)} records have a matching image file on disk.")
    return df


def leakage_safe_split(df, test_size=0.15, val_size=0.15, seed=42):

    lesion_df = (
        df[["lesion_id", "dx"]]
        .drop_duplicates(subset=["lesion_id"])
        .reset_index(drop=True)
    )

    print(f"[Split] Unique lesions: {len(lesion_df)}")

    # Train vs temporary set
    train_lesions, temp_lesions = train_test_split(
        lesion_df,
        test_size=(test_size + val_size),
        random_state=seed,
        stratify=lesion_df["dx"]
    )

    # Validation vs test
    relative_val_size = val_size / (test_size + val_size)

    val_lesions, test_lesions = train_test_split(
        temp_lesions,
        test_size=(1 - relative_val_size),
        random_state=seed,
        stratify=temp_lesions["dx"]
    )

    # Convert lesion IDs back to image rows
    train_df = df[
        df["lesion_id"].isin(train_lesions["lesion_id"])
    ].reset_index(drop=True)

    val_df = df[
        df["lesion_id"].isin(val_lesions["lesion_id"])
    ].reset_index(drop=True)

    test_df = df[
        df["lesion_id"].isin(test_lesions["lesion_id"])
    ].reset_index(drop=True)

    print(
        f"[Split] Train: {len(train_df)} images | "
        f"Validation: {len(val_df)} images | "
        f"Test: {len(test_df)} images"
    )

    print("\n[Split] Training class distribution:")
    print(train_df["dx"].value_counts(normalize=True).sort_index())

    print("\n[Split] Validation class distribution:")
    print(val_df["dx"].value_counts(normalize=True).sort_index())

    print("\n[Split] Test class distribution:")
    print(test_df["dx"].value_counts(normalize=True).sort_index())

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 3. DATA GENERATORS (PREPROCESSING + AUGMENTATION)
# ---------------------------------------------------------------------------
def build_generators(train_df, val_df, test_df):
    """
    Training generator: includes stronger augmentation (flip, rotation,
    zoom, shift, shear, brightness) than the baseline, since the enriched
    head/deeper fine-tuning has more capacity to overfit.
    Validation/Test generators: preprocessing only, NO augmentation
    (keeps evaluation representative of unseen, real-world data). TTA is
    applied separately at evaluation time (see evaluate_model), using its
    own light augmentation generator.
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,   # ResNet50-specific normalization
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,               # NEW
        zoom_range=0.2,
        brightness_range=[0.85, 1.15], # NEW: dermoscope lighting varies across sources
        horizontal_flip=True,
        vertical_flip=True,
    )
    eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_dataframe(
        train_df, x_col="image_path", y_col="dx",
        target_size=IMG_SIZE, class_mode="categorical",
        classes=CLASS_NAMES, batch_size=BATCH_SIZE, shuffle=True, seed=42,
    )
    val_gen = eval_datagen.flow_from_dataframe(
        val_df, x_col="image_path", y_col="dx",
        target_size=IMG_SIZE, class_mode="categorical",
        classes=CLASS_NAMES, batch_size=BATCH_SIZE, shuffle=False,
    )
    test_gen = eval_datagen.flow_from_dataframe(
        test_df, x_col="image_path", y_col="dx",
        target_size=IMG_SIZE, class_mode="categorical",
        classes=CLASS_NAMES, batch_size=BATCH_SIZE, shuffle=False,
    )
    return train_gen, val_gen, test_gen


class MixupGenerator(tf.keras.utils.Sequence):
    """
    NEW: wraps a Keras generator and applies mixup (Zhang et al., 2018) —
    each batch is replaced with a convex combination of two random batches,
    both images and one-hot labels. This regularizes the enriched head and
    tends to improve generalization + calibration on imbalanced medical
    image datasets. Only used for the training generator; validation/test
    stay untouched so evaluation numbers remain honest.
    """
    def __init__(self, generator, alpha=0.2):
        self.generator = generator
        self.alpha = alpha

    def __len__(self):
        return len(self.generator)

    def on_epoch_end(self):
        if hasattr(self.generator, "on_epoch_end"):
            self.generator.on_epoch_end()

    def __getitem__(self, index):
        x1, y1 = self.generator[index]
        # pull a second, randomly shuffled batch from elsewhere in the epoch
        other_index = np.random.randint(0, len(self.generator))
        x2, y2 = self.generator[other_index]

        batch_size = min(len(x1), len(x2))
        x1, y1, x2, y2 = x1[:batch_size], y1[:batch_size], x2[:batch_size], y2[:batch_size]

        lam = np.random.beta(self.alpha, self.alpha, size=batch_size).astype("float32")
        lam_x = lam.reshape(batch_size, 1, 1, 1)
        lam_y = lam.reshape(batch_size, 1)

        mixed_x = lam_x * x1 + (1 - lam_x) * x2
        mixed_y = lam_y * y1 + (1 - lam_y) * y2
        return mixed_x, mixed_y


# ---------------------------------------------------------------------------
# 4. CLASS WEIGHTS (IMBALANCE HANDLING) + FOCAL LOSS
# ---------------------------------------------------------------------------
def get_class_weights(train_df):
    """
    Computes class weights inversely proportional to class frequency,
    so the loss function penalizes mistakes on minority classes
    (e.g., melanoma, dermatofibroma) more heavily than on the majority
    class (melanocytic nevus). Also used to build the per-class alpha
    vector for the focal loss below.
    """
    labels = train_df["dx"].values
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(CLASS_NAMES),
        y=labels,
    )
    class_weight_dict = {i: w for i, w in enumerate(weights)}
    print("[Class Weights]", class_weight_dict)
    return class_weight_dict


def make_categorical_focal_loss(alpha_vector, gamma=2.0, label_smoothing=0.1):
    """
    NEW: class-balanced categorical focal loss with label smoothing.

    Focal loss multiplies the standard cross-entropy term for each sample
    by (1 - p_t)^gamma, where p_t is the model's predicted probability for
    the true class. Easy, already-well-classified examples (p_t close to
    1, mostly "nv" here) get their loss shrunk toward zero, while hard or
    minority-class examples keep a much larger gradient signal — this is
    what lets it out-perform class_weight-only cross-entropy on datasets
    as skewed as HAM10000 (~67% of images are "nv").

    alpha_vector: per-class weights (we reuse the class_weight_dict values,
    normalized) so focal loss is *combined with*, not instead of, the
    existing imbalance handling.
    """
    alpha_vector = tf.constant(alpha_vector, dtype=tf.float32)

    def focal_loss(y_true, y_pred):
        if label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)

        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1.0 - p_t, gamma)
        alpha_t = tf.reduce_sum(y_true * alpha_vector, axis=-1, keepdims=True)
        loss = alpha_t * focal_weight * cross_entropy
        return tf.reduce_sum(loss, axis=-1)

    return focal_loss


# ---------------------------------------------------------------------------
# 5. MODEL ARCHITECTURE — MODIFIED RESNET50 TRANSFER LEARNING
# ---------------------------------------------------------------------------
def build_resnet50_model():
    """
    Builds the CNN:
      - ResNet50 backbone, pretrained on ImageNet, top classification layer removed
      - GlobalAveragePooling2D + GlobalMaxPooling2D concatenated (NEW)
        -> average pooling captures overall lesion texture/color,
           max pooling captures the single most salient (often
           highest-contrast/border) region; combining both is a common
           trick in the "modified ResNet50" literature for lesion images
      - BatchNorm -> Dense(1024, relu, L2) -> Dropout(0.4)   (NEW, deeper)
      - BatchNorm -> Dense(512, relu, L2)  -> Dropout(0.3)
      - Dense(NUM_CLASSES, softmax) -> final class probabilities
    """
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,          # remove ImageNet's original 1000-class head
        input_shape=(*IMG_SIZE, 3),
    )
    base_model.trainable = False    # freeze backbone initially (Stage 6, Phase 1)

    avg_pool = GlobalAveragePooling2D()(base_model.output)
    max_pool = GlobalMaxPooling2D()(base_model.output)
    x = Concatenate()([avg_pool, max_pool])

    x = BatchNormalization()(x)
    x = Dense(1024, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.4)(x)

    x = BatchNormalization()(x)
    x = Dense(512, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.3)(x)

    predictions = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model


# ---------------------------------------------------------------------------
# 6. TRAINING (THREE-PHASE: HEAD-ONLY, PARTIAL FINE-TUNE, FULL FINE-TUNE)
# ---------------------------------------------------------------------------
def train_model(model, base_model, train_gen, val_gen, class_weights):
    checkpoint_path = os.path.join(MODEL_OUT_DIR, "best_resnet50_ham10000.h5")

    callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
    ]

    # Build the focal-loss alpha vector from the same class weights used
    # elsewhere, normalized so the loss scale stays reasonable.
    alpha_raw = np.array([class_weights[i] for i in range(NUM_CLASSES)], dtype="float32")
    alpha_vector = alpha_raw / alpha_raw.sum() * NUM_CLASSES
    loss_fn = make_categorical_focal_loss(alpha_vector, gamma=FOCAL_GAMMA,
                                           label_smoothing=LABEL_SMOOTHING)

    # class_weight is passed as None to model.fit when using focal loss,
    # since alpha_vector already encodes the same imbalance correction —
    # applying both would double-penalize minority classes.
    fit_class_weight = None

    train_source = MixupGenerator(train_gen, alpha=MIXUP_ALPHA) if USE_MIXUP else train_gen

    # ---- Phase 1: train only the new head, backbone frozen ----
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE_HEAD),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print("\n[Phase 1] Training classification head (backbone frozen)...")
    model.fit(
        train_source,
        validation_data=val_gen,
        epochs=EPOCHS_HEAD,
        class_weight=fit_class_weight,
        callbacks=callbacks,
    )

    # ---- Phase 2: unfreeze top backbone layers, fine-tune at low LR ----
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 80   # unfreeze only the last 80 layers
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    steps_per_epoch = len(train_gen)
    lr_schedule_p2 = CosineDecay(
        initial_learning_rate=LEARNING_RATE_FINE,
        decay_steps=steps_per_epoch * EPOCHS_FINE,
    )
    model.compile(
        optimizer=Adam(learning_rate=lr_schedule_p2),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print("\n[Phase 2] Fine-tuning top backbone layers (last 80 layers unfrozen)...")
    model.fit(
        train_source,
        validation_data=val_gen,
        epochs=EPOCHS_FINE,
        class_weight=fit_class_weight,
        callbacks=callbacks,
    )

    # ---- Phase 3 (NEW): unfreeze the entire backbone, fine-tune at a very ----
    # ---- low, cosine-decayed LR. This is where most "modified ResNet50" ----
    # ---- papers pick up their last couple of accuracy points, letting ----
    # ---- early conv layers adapt slightly to dermoscopic color/texture. ----
    for layer in base_model.layers:
        layer.trainable = True

    lr_schedule_p3 = CosineDecay(
        initial_learning_rate=LEARNING_RATE_FINE2,
        decay_steps=steps_per_epoch * EPOCHS_FINE2,
    )
    model.compile(
        optimizer=Adam(learning_rate=lr_schedule_p3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print("\n[Phase 3] Fine-tuning the FULL backbone at a very low LR...")
    history = model.fit(
        train_source,
        validation_data=val_gen,
        epochs=EPOCHS_FINE2,
        class_weight=fit_class_weight,
        callbacks=callbacks,
    )

    return model, history, checkpoint_path


# ---------------------------------------------------------------------------
# 7. EVALUATION (WITH TEST-TIME AUGMENTATION)
# ---------------------------------------------------------------------------
def _tta_predict(model, test_df):
    """
    NEW: test-time augmentation. Runs several light-augmentation passes
    over the test set and averages the softmax outputs, which typically
    gives both a small accuracy bump and better-calibrated confidence
    scores than a single forward pass (relevant for your downstream
    SHAP confidence-stratified reliability analysis).
    """
    tta_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05,
        horizontal_flip=True,
    )
    all_probs = []
    for i in range(TTA_STEPS):
        gen = tta_datagen.flow_from_dataframe(
            test_df, x_col="image_path", y_col="dx",
            target_size=IMG_SIZE, class_mode="categorical",
            classes=CLASS_NAMES, batch_size=BATCH_SIZE, shuffle=False, seed=100 + i,
        )
        probs = model.predict(gen, verbose=0)
        all_probs.append(probs)
    return np.mean(all_probs, axis=0)


def evaluate_model(model, test_gen, test_df=None):
    """
    Computes Accuracy, Precision, Recall, F1 (per-class and weighted average),
    ROC-AUC (one-vs-rest), and a full confusion matrix — per Methodology Stage 8.

    If USE_TTA is True and test_df is provided, predictions are averaged
    over TTA_STEPS augmented passes instead of a single forward pass.
    """
    test_gen.reset()
    y_true = test_gen.classes

    if USE_TTA and test_df is not None:
        print(f"\n[Evaluation] Using test-time augmentation ({TTA_STEPS} passes)...")
        y_pred_probs = _tta_predict(model, test_df)
    else:
        y_pred_probs = model.predict(test_gen, verbose=1)

    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n===== Classification Report (per-class precision/recall/F1) =====")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted")
    recall = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    # One-vs-rest AUC requires one-hot true labels
    y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=NUM_CLASSES)
    auc = roc_auc_score(y_true_onehot, y_pred_probs, average="weighted", multi_class="ovr")

    cm = confusion_matrix(y_true, y_pred)

    print(f"\nOverall Accuracy : {acc:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall   : {recall:.4f}  (pay special attention to MEL recall)")
    print(f"Weighted F1-score : {f1:.4f}")
    print(f"Weighted ROC-AUC  : {auc:.4f}")
    print("\nConfusion Matrix:\n", cm)

    # Save raw predictions — needed later for the SHAP confidence-stratified analysis
    results_df = pd.DataFrame({
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "predicted_label": [CLASS_NAMES[i] for i in y_pred],
        "confidence": y_pred_probs.max(axis=1),
        "correct": (y_true == y_pred),
    })
    results_df.to_csv(os.path.join(MODEL_OUT_DIR, "test_predictions.csv"), index=False)
    print(f"\n[Saved] Per-image predictions + confidence scores -> "
          f"{os.path.join(MODEL_OUT_DIR, 'test_predictions.csv')}")
    print("(This file is the direct input for the SHAP confidence-stratified reliability analysis.)")

    return results_df, cm


# ---------------------------------------------------------------------------
# RESUME PHASE 3 ONLY
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    print("=== Loading metadata and recreating the same data split ===")
    df = load_and_clean_metadata(METADATA_CSV)
    train_df, val_df, test_df = leakage_safe_split(df)

    print("\n=== Building Phase 3 training generator with batch size 8 ===")

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        brightness_range=[0.85, 1.15],
        horizontal_flip=True,
        vertical_flip=True,
    )

    eval_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    phase3_train_gen = train_datagen.flow_from_dataframe(
        train_df,
        x_col="image_path",
        y_col="dx",
        target_size=IMG_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        batch_size=8,
        shuffle=True,
        seed=42,
    )

    val_gen = eval_datagen.flow_from_dataframe(
        val_df,
        x_col="image_path",
        y_col="dx",
        target_size=IMG_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_gen = eval_datagen.flow_from_dataframe(
        test_df,
        x_col="image_path",
        y_col="dx",
        target_size=IMG_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\n=== Loading saved Phase 2 checkpoint ===")

    checkpoint_path = os.path.join(
        MODEL_OUT_DIR,
        "best_resnet50_ham10000.h5"
    )

    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    print("[OK] Checkpoint loaded successfully.")
    print("Input shape :", model.input_shape)
    print("Output shape:", model.output_shape)
    # ---------------------------------------------------------------
    # 4. Find the end of the ResNet50 backbone
    # ---------------------------------------------------------------
    backbone_end = None

    for i, layer in enumerate(model.layers):
        if layer.name == "global_average_pooling2d":
            backbone_end = i
            break

    if backbone_end is None:
        raise RuntimeError(
            "Could not identify the end of the ResNet50 backbone."
        )

    print(
        "[OK] ResNet50 backbone ends at layer index:",
        backbone_end
    )

    # ---------------------------------------------------------------
    # 5. Unfreeze the FULL ResNet50 backbone
    # ---------------------------------------------------------------
    for layer in model.layers[:backbone_end]:
        layer.trainable = True

    print("[OK] Full ResNet50 backbone is trainable.")

    # -----------------------------------------------------------------------
    # Focal loss
    # -----------------------------------------------------------------------
    class_weights = get_class_weights(train_df)

    alpha_raw = np.array(
        [class_weights[i] for i in range(NUM_CLASSES)],
        dtype="float32"
    )

    alpha_vector = alpha_raw / alpha_raw.sum() * NUM_CLASSES

    loss_fn = make_categorical_focal_loss(
        alpha_vector,
        gamma=FOCAL_GAMMA,
        label_smoothing=LABEL_SMOOTHING
    )

    # -----------------------------------------------------------------------
    # Mixup
    # -----------------------------------------------------------------------
    train_source = (
        MixupGenerator(phase3_train_gen, alpha=MIXUP_ALPHA)
        if USE_MIXUP
        else phase3_train_gen
    )

    # -----------------------------------------------------------------------
    # Phase 3 learning-rate schedule
    # -----------------------------------------------------------------------
    steps_per_epoch = len(phase3_train_gen)

    lr_schedule_p3 = CosineDecay(
        initial_learning_rate=LEARNING_RATE_FINE2,
        decay_steps=steps_per_epoch * EPOCHS_FINE2,
    )

    model.compile(
        optimizer=Adam(learning_rate=lr_schedule_p3),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True
        ),
    ]

    print("\n============================================================")
    print("PHASE 3 RESUMED")
    print("Full ResNet50 backbone + batch size 8")
    print("Learning rate:", LEARNING_RATE_FINE2)
    print("Epochs:", EPOCHS_FINE2)
    print("============================================================")

    history = model.fit(
        train_source,
        validation_data=val_gen,
        epochs=EPOCHS_FINE2,
        class_weight=None,
        callbacks=callbacks,
    )

    print("\n=== Phase 3 complete ===")
    print(f"[Saved] Best model checkpoint -> {checkpoint_path}")

    print("\n=== Evaluating on held-out test set with TTA ===")

    results_df, cm = evaluate_model(
        model,
        test_gen,
        test_df=test_df
    )

    print("\nDone.")