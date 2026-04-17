"""
main.py — Entry point for the AI Health Monitoring & Blood Pressure Prediction System.

Usage:
    python main.py train              # Train models
    python main.py predict --age 45 --bmi 28 ...
    python main.py simulate           # Run stateful simulation
    python main.py evaluate           # Print metrics

    python main.py                    # Default: train + demo prediction
"""

import sys
from cli import main as cli_main, cmd_train


class _DefaultArgs:
    """Default arguments for the train command."""
    samples = 3000


def run_default():
    """Run default pipeline: train models and make a demo prediction."""
    from config import SYSTEM_NAME, SYSTEM_VERSION, SYSTEM_TAGLINE
    print("\n" + "=" * 60)
    print(f"  {SYSTEM_NAME} v{SYSTEM_VERSION}")
    print(f"  {SYSTEM_TAGLINE}")
    print("=" * 60)

    # Train
    cmd_train(_DefaultArgs())

    # Demo prediction
    print("\n" + "=" * 60)
    print("  DEMO PREDICTION (interpretable pipeline)")
    print("=" * 60)

    from models import load_all_models
    from utils import predict_full_pipeline, print_prediction

    regressor, scaler, classifier, metadata = load_all_models()
    print(f"  Regressor:  {metadata.get('regressor_name', '?')}")
    print(f"  Pipeline:   regression -> raw BP -> scaler -> scaled BP -> risk")

    demo_patient = {
        "age": 55, "bmi": 30.0, "heart_rate": 85,
        "sodium": 142, "potassium": 4.0,
        "stress_level": 7, "activity_level": 3,
    }

    print("\n  Demo Patient:")
    for k, v in demo_patient.items():
        print(f"    {k:<15s}: {v}")

    prediction = predict_full_pipeline(demo_patient, regressor, scaler, metadata)
    print_prediction(prediction)

    print("\n  [OK] System ready. Use CLI commands for more:")
    print("    python main.py train")
    print("    python main.py predict --age 45 --bmi 28 --heart_rate 75 --sodium 138 --potassium 4.2 --stress_level 6 --activity_level 4")
    print("    python main.py simulate --steps 10")
    print("    python main.py evaluate")
    print("    python api.py")
    print("    streamlit run ui.py")


def main():
    """Main entry point — delegates to CLI or runs default."""
    if len(sys.argv) > 1:
        cli_main()
    else:
        run_default()


if __name__ == "__main__":
    main()
