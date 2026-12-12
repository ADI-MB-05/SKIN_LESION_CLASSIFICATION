"""
explainability_pipeline.py

Stages 9-13 ONLY.

IMPORTANT:
This script REUSES the already-trained model.
It does NOT retrain the model.

Fixes:
    - Missing image_id in test_predictions.csv
    - HAM10000 images split across part_1 / part_2
    - SHAP output shape differences
    - Robustness cosine errors
    - Missing segmentation masks
"""

import os
import numpy as np
import pandas as pd
import cv2
import shap
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

from sklearn.model_selection import train_test_split
from scipy.stats import kruskal
from scipy.spatial.distance import cosine


# ============================================================================
# CONFIGURATION
# ============================================================================

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

NUM_CLASSES = 7


# ============================================================================
# PATHS
# ============================================================================

METADATA_CSV = os.path.join(
    "data",
    "HAM10000_metadata.csv"
)

MODEL_PATH = os.path.join(
    "outputs",
    "models",
    "best_resnet50_ham10000.h5"
)

PREDICTIONS_CSV = os.path.join(
    "outputs",
    "models",
    "test_predictions.csv"
)

RESULTS_DIR = os.path.join(
    "outputs",
    "explainability"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================================
# IMAGE DIRECTORIES
# ============================================================================

IMAGE_DIRS = [

    os.path.join(
        "data",
        "HAM10000_images"
    ),

    os.path.join(
        "data",
        "HAM10000_images_part_1"
    ),

    os.path.join(
        "data",
        "HAM10000_images_part_2"
    )
]


# ============================================================================
# SHAP SETTINGS
# ============================================================================

SHAP_SUBSET_SIZE = 150

BACKGROUND_SIZE = 50

TOP_FRACTION = 0.10


# ============================================================================
# FIND IMAGE
# ============================================================================

def find_image_path(image_id):

    image_id = str(
        image_id
    )

    for directory in IMAGE_DIRS:

        path = os.path.join(
            directory,
            image_id + ".jpg"
        )

        if os.path.exists(path):

            return path

    raise FileNotFoundError(
        f"\nImage not found: {image_id}.jpg\n"
        f"Searched folders:\n"
        + "\n".join(IMAGE_DIRS)
    )


# ============================================================================
# LOAD IMAGE
# ============================================================================

def load_image(
    path,
    size=IMG_SIZE
):

    image = cv2.imread(path)

    if image is None:

        raise FileNotFoundError(
            f"Could not read image:\n{path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        size
    )

    return image.astype(
        np.float32
    )


# ============================================================================
# LOAD MASK
# ============================================================================

def load_mask(
    image_id,
    size=IMG_SIZE
):

    image_id = str(
        image_id
    )

    mask_dirs = [

        os.path.join(
            "data",
            "HAM10000_segmentations"
        ),

        os.path.join(
            "data",
            "HAM10000_masks"
        )
    ]

    possible_names = [

        image_id + "_segmentation.png",

        image_id + ".png"
    ]

    for directory in mask_dirs:

        for filename in possible_names:

            path = os.path.join(
                directory,
                filename
            )

            if os.path.exists(path):

                mask = cv2.imread(
                    path,
                    cv2.IMREAD_GRAYSCALE
                )

                if mask is None:
                    continue

                mask = cv2.resize(
                    mask,
                    size
                )

                return (
                    mask > 127
                ).astype(
                    np.uint8
                )

    return None


# ============================================================================
# FIX MISSING IMAGE_ID
# ============================================================================

def fix_prediction_csv():

    print(
        "\n[FIX] Loading existing predictions..."
    )

    if not os.path.exists(
        PREDICTIONS_CSV
    ):

        raise FileNotFoundError(
            f"Prediction file not found:\n"
            f"{PREDICTIONS_CSV}"
        )

    results_df = pd.read_csv(
        PREDICTIONS_CSV
    )

    print(
        f"[FIX] Prediction rows: "
        f"{len(results_df)}"
    )


    # ------------------------------------------------------------------------
    # If image_id already exists, we're done.
    # ------------------------------------------------------------------------

    if "image_id" in results_df.columns:

        print(
            "[FIX] image_id already exists."
        )

        return results_df


    print(
        "[FIX] image_id is missing."
    )

    print(
        "[FIX] Reconstructing image IDs from HAM10000 metadata..."
    )


    # ------------------------------------------------------------------------
    # Load metadata
    # ------------------------------------------------------------------------

    if not os.path.exists(
        METADATA_CSV
    ):

        raise FileNotFoundError(
            f"Metadata not found:\n"
            f"{METADATA_CSV}"
        )

    df = pd.read_csv(
        METADATA_CSV
    )


    # ------------------------------------------------------------------------
    # Same metadata cleaning used during training
    # ------------------------------------------------------------------------

    df = df.dropna(
        subset=[
            "image_id",
            "dx"
        ]
    )

    df = df.drop_duplicates(
        subset=[
            "image_id"
        ]
    )

    df = df[
        df["dx"].isin(
            CLASS_NAMES
        )
    ].copy()


    # ------------------------------------------------------------------------
    # Find images in part_1 / part_2
    # ------------------------------------------------------------------------

    valid = []

    for image_id in df["image_id"]:

        try:

            find_image_path(
                image_id
            )

            valid.append(True)

        except FileNotFoundError:

            valid.append(False)


    df = df[
        valid
    ].reset_index(
        drop=True
    )


    print(
        f"[FIX] Valid metadata records: "
        f"{len(df)}"
    )


    # ------------------------------------------------------------------------
    # Recreate EXACT lesion-level split
    # ------------------------------------------------------------------------

    unique_lesions = df[
        "lesion_id"
    ].unique()


    train_lesions, temp_lesions = train_test_split(

        unique_lesions,

        test_size=0.30,

        random_state=42
    )


    relative_val_size = 0.15 / 0.30


    val_lesions, test_lesions = train_test_split(

        temp_lesions,

        test_size=(
            1 - relative_val_size
        ),

        random_state=42
    )


    test_df = df[
        df["lesion_id"].isin(
            test_lesions
        )
    ].reset_index(
        drop=True
    )


    print(
        f"[FIX] Reconstructed test images: "
        f"{len(test_df)}"
    )


    # ------------------------------------------------------------------------
    # VERY IMPORTANT SAFETY CHECK
    # ------------------------------------------------------------------------

    if len(test_df) != len(results_df):

        raise RuntimeError(
            "\n\n"
            "IMAGE-ID RECONSTRUCTION FAILED SAFELY.\n\n"
            f"Prediction CSV rows : {len(results_df)}\n"
            f"Reconstructed test rows : {len(test_df)}\n\n"
            "The existing prediction file cannot be safely matched "
            "to image IDs with the current dataset structure."
        )


    # ------------------------------------------------------------------------
    # Add image_id
    # ------------------------------------------------------------------------

    results_df.insert(

        0,

        "image_id",

        test_df[
            "image_id"
        ].astype(
            str
        ).values
    )


    # ------------------------------------------------------------------------
    # Save corrected predictions
    # ------------------------------------------------------------------------

    results_df.to_csv(

        PREDICTIONS_CSV,

        index=False
    )


    print(
        "\n[FIX] SUCCESS!"
    )

    print(
        "[FIX] image_id has been added to:"
    )

    print(
        PREDICTIONS_CSV
    )

    print(
        "\n[FIX] Columns:"
    )

    print(
        list(
            results_df.columns
        )
    )


    return results_df


# ============================================================================
# SHAP OUTPUT HANDLER
# ============================================================================

def get_class_shap_map(
    shap_values,
    class_index
):

    if isinstance(
        shap_values,
        (list, tuple)
    ):

        if len(shap_values) == NUM_CLASSES:

            arr = np.asarray(
                shap_values[
                    class_index
                ]
            )

        else:

            arr = np.asarray(
                shap_values
            )

    else:

        arr = np.asarray(
            shap_values
        )


    # ------------------------------------------------------------------------
    # 5D
    # ------------------------------------------------------------------------

    if arr.ndim == 5:

        if arr.shape[-1] == NUM_CLASSES:

            arr = arr[
                0,
                :,
                :,
                :,
                class_index
            ]

        elif arr.shape[1] == NUM_CLASSES:

            arr = arr[
                0,
                class_index
            ]

        else:

            arr = arr[0]


    # ------------------------------------------------------------------------
    # 4D
    # ------------------------------------------------------------------------

    elif arr.ndim == 4:

        if arr.shape[0] == 1:

            arr = arr[0]

        elif arr.shape[-1] == NUM_CLASSES:

            arr = arr[
                :,
                :,
                :,
                class_index
            ]

        elif arr.shape[0] == NUM_CLASSES:

            arr = arr[
                class_index
            ]


    # ------------------------------------------------------------------------
    # 3D
    # ------------------------------------------------------------------------

    elif arr.ndim == 3:

        pass


    else:

        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{arr.shape}"
        )


    if arr.ndim != 3:

        raise ValueError(
            f"Unable to convert SHAP output "
            f"to H,W,3. Shape: {arr.shape}"
        )


    return arr


# ============================================================================
# STAGE 9 — SELECT REPRESENTATIVE IMAGES
# ============================================================================

def select_representative_subset(
    results_df
):

    print(
        "\n[SHAP] Selecting representative images..."
    )


    n = min(
        SHAP_SUBSET_SIZE,
        len(results_df)
    )


    per_group = max(
        1,
        n // (
            NUM_CLASSES * 2
        )
    )


    frames = []


    for cls in CLASS_NAMES:

        for correct_flag in [
            True,
            False
        ]:

            group = results_df[

                (
                    results_df[
                        "predicted_label"
                    ] == cls
                )

                &

                (
                    results_df[
                        "correct"
                    ].astype(bool)
                    == correct_flag
                )
            ]


            if len(group) > 0:

                frames.append(

                    group.sample(

                        n=min(
                            per_group,
                            len(group)
                        ),

                        random_state=42
                    )
                )


    if not frames:

        raise RuntimeError(
            "Could not create SHAP subset."
        )


    subset_df = pd.concat(
        frames
    ).drop_duplicates(
        subset=[
            "image_id"
        ]
    ).reset_index(
        drop=True
    )


    print(
        f"[SHAP] Selected "
        f"{len(subset_df)} images."
    )


    return subset_df


# ============================================================================
# STAGE 9 — BUILD SHAP EXPLAINER
# ============================================================================

def build_shap_explainer(
    model,
    results_df
):

    print(
        "\n[SHAP] Building explainer..."
    )


    background_size = min(
        BACKGROUND_SIZE,
        len(results_df)
    )


    background_ids = (

        results_df

        .sample(

            n=background_size,

            random_state=42

        )[
            "image_id"
        ]

        .tolist()
    )


    background_images = []


    for image_id in background_ids:

        path = find_image_path(
            image_id
        )

        image = load_image(
            path
        )

        image = preprocess_input(
            image
        )

        background_images.append(
            image
        )


    background_images = np.stack(
        background_images
    )


    print(
        f"[SHAP] Background shape: "
        f"{background_images.shape}"
    )


    explainer = shap.GradientExplainer(

        model,

        background_images
    )


    print(
        f"[SHAP] Explainer built using "
        f"{background_size} images."
    )


    return explainer


# ============================================================================
# STAGE 9 — GENERATE SHAP MAPS
# ============================================================================

def generate_shap_maps(
    explainer,
    subset_df
):

    print(
        "\n[SHAP] Generating local explanations..."
    )


    shap_maps = {}


    total = len(
        subset_df
    )


    for number, (_, row) in enumerate(

        subset_df.iterrows(),

        start=1
    ):

        image_id = str(
            row["image_id"]
        )


        print(
            f"[SHAP] {number}/{total} -> "
            f"{image_id}"
        )


        path = find_image_path(
            image_id
        )


        image = load_image(
            path
        )


        model_input = preprocess_input(
            image
        )


        model_input = np.expand_dims(
            model_input,
            axis=0
        )


        shap_values = explainer.shap_values(
            model_input
        )


        class_index = CLASS_NAMES.index(

            row[
                "predicted_label"
            ]
        )


        class_map = get_class_shap_map(

            shap_values,

            class_index
        )


        importance_map = np.sum(

            np.abs(
                class_map
            ),

            axis=-1
        )


        shap_maps[
            image_id
        ] = importance_map


    print(
        f"\n[SHAP] Generated "
        f"{len(shap_maps)} maps."
    )


    return shap_maps


# ============================================================================
# GLOBAL SHAP
# ============================================================================

def aggregate_global_shap(
    shap_maps
):

    if not shap_maps:

        raise RuntimeError(
            "No SHAP maps generated."
        )


    stacked = np.stack(
        list(
            shap_maps.values()
        )
    )


    global_map = np.mean(
        stacked,
        axis=0
    )


    path = os.path.join(

        RESULTS_DIR,

        "global_shap_map.npy"
    )


    np.save(
        path,
        global_map
    )


    print(
        f"[SHAP] Global map saved:\n{path}"
    )


    return global_map


# ============================================================================
# STAGE 10 — IoU
# ============================================================================

def compute_iou(
    shap_map,
    mask
):

    threshold = np.percentile(

        shap_map,

        80
    )


    shap_binary = (

        shap_map >= threshold

    ).astype(
        np.uint8
    )


    intersection = np.logical_and(

        shap_binary,

        mask
    ).sum()


    union = np.logical_or(

        shap_binary,

        mask
    ).sum()


    if union == 0:

        return None


    return (
        intersection /
        union
    )


def clinical_relevance_assessment(

    shap_maps,

    subset_df
):

    print(
        "\n[Clinical Validation] "
        "Computing SHAP-lesion IoU..."
    )


    records = []


    for _, row in subset_df.iterrows():

        image_id = str(
            row["image_id"]
        )


        mask = load_mask(
            image_id
        )


        if mask is None:

            continue


        if image_id not in shap_maps:

            continue


        iou = compute_iou(

            shap_maps[
                image_id
            ],

            mask
        )


        records.append({

            "image_id":
                image_id,

            "iou":
                iou,

            "correct":
                row["correct"],

            "confidence":
                row["confidence"]
        })


    iou_df = pd.DataFrame(
        records
    )


    if len(iou_df) > 0:

        print(
            f"[Clinical Validation] "
            f"Mean IoU: "
            f"{iou_df['iou'].mean():.4f}"
        )


        iou_df.to_csv(

            os.path.join(

                RESULTS_DIR,

                "clinical_iou_results.csv"
            ),

            index=False
        )

    else:

        print(
            "[Clinical Validation] "
            "No segmentation masks found."
        )

        print(
            "[Clinical Validation] "
            "IoU skipped."
        )


    return iou_df


# ============================================================================
# STAGE 11 — ROBUSTNESS
# ============================================================================

def apply_small_transformation(
    image
):

    h, w = image.shape[:2]


    matrix = cv2.getRotationMatrix2D(

        (
            w / 2,
            h / 2
        ),

        8,

        1.0
    )


    rotated = cv2.warpAffine(

        image,

        matrix,

        (
            w,
            h
        ),

        borderMode=cv2.BORDER_REFLECT
    )


    return np.clip(

        rotated * 1.1,

        0,

        255
    ).astype(
        np.float32
    )


def robustness_test(

    model,

    explainer,

    subset_df,

    n_samples=30
):

    print(
        "\n[Robustness] Testing explanation stability..."
    )


    sample_df = subset_df.sample(

        n=min(
            n_samples,
            len(subset_df)
        ),

        random_state=42
    )


    records = []


    for number, (_, row) in enumerate(

        sample_df.iterrows(),

        start=1
    ):

        image_id = str(
            row["image_id"]
        )


        print(
            f"[Robustness] "
            f"{number}/{len(sample_df)} -> "
            f"{image_id}"
        )


        path = find_image_path(
            image_id
        )


        original = load_image(
            path
        )


        transformed = apply_small_transformation(
            original
        )


        original_input = np.expand_dims(

            preprocess_input(
                original
            ),

            axis=0
        )


        transformed_input = np.expand_dims(

            preprocess_input(
                transformed
            ),

            axis=0
        )


        original_pred = np.argmax(

            model.predict(

                original_input,

                verbose=0
            ),

            axis=1
        )[0]


        transformed_pred = np.argmax(

            model.predict(

                transformed_input,

                verbose=0
            ),

            axis=1
        )[0]


        if original_pred != transformed_pred:

            continue


        original_shap = get_class_shap_map(

            explainer.shap_values(
                original_input
            ),

            original_pred
        )


        transformed_shap = get_class_shap_map(

            explainer.shap_values(
                transformed_input
            ),

            transformed_pred
        )


        original_flat = np.sum(

            np.abs(
                original_shap
            ),

            axis=-1

        ).flatten()


        transformed_flat = np.sum(

            np.abs(
                transformed_shap
            ),

            axis=-1

        ).flatten()


        if (

            np.linalg.norm(
                original_flat
            ) == 0

            or

            np.linalg.norm(
                transformed_flat
            ) == 0

        ):

            similarity = 0.0

        else:

            similarity = (

                1 -

                cosine(

                    original_flat,

                    transformed_flat
                )
            )


        records.append({

            "image_id":
                image_id,

            "shap_similarity":
                similarity
        })


    robustness_df = pd.DataFrame(
        records
    )


    if len(robustness_df) > 0:

        print(

            f"\n[Robustness] "
            f"Mean SHAP stability: "
            f"{robustness_df['shap_similarity'].mean():.4f}"
        )


        robustness_df.to_csv(

            os.path.join(

                RESULTS_DIR,

                "robustness_results.csv"
            ),

            index=False
        )

    else:

        print(
            "[Robustness] "
            "No stable predictions available."
        )


    return robustness_df


# ============================================================================
# STAGE 12 — RELIABILITY
# ============================================================================

def compute_concentration(
    shap_map
):

    flat = shap_map.flatten()


    total = np.sum(
        flat
    )


    if total <= 0:

        return 0.0


    n_top = max(

        1,

        int(
            len(flat) *
            TOP_FRACTION
        )
    )


    top_importance = np.sum(

        np.sort(
            flat
        )[
            -n_top:
        ]
    )


    return (
        top_importance /
        total
    )


def confidence_stratified_analysis(

    shap_maps,

    subset_df,

    threshold=0.7
):

    print(
        "\n[Confidence-Stratified Reliability]"
    )


    records = []


    for _, row in subset_df.iterrows():

        image_id = str(
            row["image_id"]
        )


        if image_id not in shap_maps:

            continue


        concentration = compute_concentration(

            shap_maps[
                image_id
            ]
        )


        confidence_group = (

            "high_conf"

            if row[
                "confidence"
            ] >= threshold

            else

            "low_conf"
        )


        correctness_group = (

            "correct"

            if bool(
                row["correct"]
            )

            else

            "incorrect"
        )


        records.append({

            "image_id":
                image_id,

            "group":
                confidence_group
                + "_"
                + correctness_group,

            "confidence":
                row["confidence"],

            "correct":
                row["correct"],

            "shap_concentration":
                concentration
        })


    reliability_df = pd.DataFrame(
        records
    )


    if len(reliability_df) == 0:

        print(
            "[Reliability] No records."
        )

        return reliability_df


    reliability_df.to_csv(

        os.path.join(

            RESULTS_DIR,

            "confidence_reliability_results.csv"
        ),

        index=False
    )


    print(
        reliability_df
        .groupby(
            "group"
        )[
            "shap_concentration"
        ]
        .describe()
    )


    groups = []


    for _, group in reliability_df.groupby(
        "group"
    ):

        values = group[
            "shap_concentration"
        ].values


        if len(values) > 1:

            groups.append(
                values
            )


    if len(groups) >= 2:

        statistic, p_value = kruskal(
            *groups
        )


        print(
            f"\nKruskal-Wallis H-statistic: "
            f"{statistic:.4f}"
        )


        print(
            f"Kruskal-Wallis p-value: "
            f"{p_value:.4f}"
        )

    else:

        print(
            "\nNot enough populated groups "
            "for Kruskal-Wallis test."
        )


    return reliability_df


# ============================================================================
# STAGE 13 — FINAL REPORT
# ============================================================================

def final_assessment_report(

    results_df,

    iou_df,

    robustness_df,

    reliability_df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL THREE-LEVEL ASSESSMENT REPORT"
    )

    print(
        "=" * 70
    )


    accuracy = (

        results_df[
            "correct"
        ]
        .astype(bool)
        .mean()
    )


    print(
        "\n1. PREDICTIVE PERFORMANCE"
    )

    print(
        f"   Test accuracy: "
        f"{accuracy:.4f}"
    )


    print(
        "\n2. EXPLANATION QUALITY"
    )


    if len(robustness_df) > 0:

        print(

            f"   Mean SHAP stability: "
            f"{robustness_df['shap_similarity'].mean():.4f}"
        )


    if len(reliability_df) > 0:

        print(

            f"   Mean SHAP concentration: "
            f"{reliability_df['shap_concentration'].mean():.4f}"
        )


    print(
        "\n3. CLINICAL RELEVANCE"
    )


    if len(iou_df) > 0:

        print(

            f"   Mean SHAP-lesion IoU: "
            f"{iou_df['iou'].mean():.4f}"
        )

    else:

        print(
            "   IoU not computed "
            "(segmentation masks unavailable)."
        )


    print(
        "\n" + "=" * 70
    )


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    print(
        "\n=== Loading EXISTING trained model ==="
    )


    # ------------------------------------------------------------------------
    # Check model
    # ------------------------------------------------------------------------

    if not os.path.exists(
        MODEL_PATH
    ):

        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )


    print(
        f"[OK] Model found:\n{MODEL_PATH}"
    )


    print(
        "\n[IMPORTANT] NO TRAINING WILL BE PERFORMED."
    )


    # ------------------------------------------------------------------------
    # Load existing model
    # ------------------------------------------------------------------------

    model = load_model(
        MODEL_PATH
    )


    print(
        "[OK] Existing trained model loaded."
    )


    # ------------------------------------------------------------------------
    # FIX image_id
    # ------------------------------------------------------------------------

    results_df = fix_prediction_csv()


    # ------------------------------------------------------------------------
    # Stage 9
    # ------------------------------------------------------------------------

    print(
        "\n=== Stage 9: SHAP Explainability ==="
    )


    subset_df = select_representative_subset(
        results_df
    )


    explainer = build_shap_explainer(

        model,

        results_df
    )


    shap_maps = generate_shap_maps(

        explainer,

        subset_df
    )


    aggregate_global_shap(
        shap_maps
    )


    # ------------------------------------------------------------------------
    # Stage 10
    # ------------------------------------------------------------------------

    print(
        "\n=== Stage 10: Clinical Relevance ==="
    )


    iou_df = clinical_relevance_assessment(

        shap_maps,

        subset_df
    )


    # ------------------------------------------------------------------------
    # Stage 11
    # ------------------------------------------------------------------------

    print(
        "\n=== Stage 11: Robustness ==="
    )


    robustness_df = robustness_test(

        model,

        explainer,

        subset_df
    )


    # ------------------------------------------------------------------------
    # Stage 12
    # ------------------------------------------------------------------------

    print(
        "\n=== Stage 12: Reliability ==="
    )


    reliability_df = confidence_stratified_analysis(

        shap_maps,

        subset_df
    )


    # ------------------------------------------------------------------------
    # Stage 13
    # ------------------------------------------------------------------------

    print(
        "\n=== Stage 13: Final Assessment ==="
    )


    final_assessment_report(

        results_df,

        iou_df,

        robustness_df,

        reliability_df
    )


    print(
        "\n" + "=" * 70
    )

    print(
        "STAGES 9-13 COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nResults saved under:\n"
        f"{RESULTS_DIR}"
    )