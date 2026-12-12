import os
import sys
import subprocess


MODEL_PATH = os.path.join(
    "outputs",
    "models",
    "best_resnet50_ham10000.h5"
)


def main():

    print("\n" + "=" * 70)
    print("REUSE MODE - NO RETRAINING")
    print("=" * 70)

    if not os.path.exists(MODEL_PATH):

        print("\n[ERROR] Trained model not found:")
        print(MODEL_PATH)

        sys.exit(1)

    print("\n[OK] Existing trained model found:")
    print(MODEL_PATH)

    print("\n[IMPORTANT]")
    print("Training will NOT be performed.")
    print("Phase 1 and Phase 2 will NOT run.")
    print("Using the already-trained model.")

    print("\n" + "=" * 70)
    print("STARTING STAGES 9-13")
    print("=" * 70)

    result = subprocess.run(
        [
            sys.executable,
            "explainability_pipeline.py"
        ]
    )

    if result.returncode != 0:

        print("\n[ERROR] Explainability pipeline failed.")

        sys.exit(result.returncode)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nResults:")
    print("outputs/explainability/")


if __name__ == "__main__":
    main()