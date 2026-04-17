"""
cli.py — Command-line interface for the health monitoring system.

Commands:
    train    -- Generate data, train classifiers + regressors, save artifacts
    predict  -- Predict BP from input features
    simulate -- Run stateful patient simulation
    evaluate -- Print metrics and generate plots
"""

import argparse
import sys
import json
import logging
import numpy as np

from config import (
    DEFAULT_NUM_SAMPLES,
    SIMULATION_DEFAULT_STEPS,
    SIMULATION_DELAY_SECONDS,
    FEATURE_NAMES,
    SYSTEM_NAME,
    SYSTEM_VERSION,
)

logger = logging.getLogger("health_monitor")


def cmd_train(args):
    """
    Train all models on synthetic data — 8-step leak-free pipeline.

    Steps:
        [1/8] Generate raw dataset (features + raw BP)
        [2/8] Split train/test BEFORE scaling
        [3/8] Fit BPScaler on TRAINING raw BP only
        [4/8] Scale BP + classify risk for train and test
        [5/8] Train 6 classification models
        [6/8] Train 4 regression models (on raw BP targets)
        [7/8] Select best classifier (macro F1) + best regressor (RMSE)
        [8/8] Save classifier + regressor + scaler + metadata + plots
    """
    from data import generate_dataset, save_dataset, classify_risk_array, print_bp_distribution
    from preprocessing import prepare_raw_data, split_all
    from scaling import BPScaler
    from models import (
        train_all_models, select_best_model,
        train_regression_models, select_best_regressor,
        save_models,
    )
    from evaluation import (
        plot_model_comparison, plot_bp_distribution, print_class_distribution,
        plot_feature_importance, plot_correlation_matrix,
        print_regression_report, print_regression_feature_importance,
    )

    print("\n" + "=" * 60)
    print("  TRAINING PIPELINE (Leak-Free)")
    print("=" * 60)

    # [1/8] Generate raw data
    n_samples = args.samples
    print(f"\n[1/8] Generating raw dataset ({n_samples} samples)...")
    df = generate_dataset(n_samples=n_samples)
    path = save_dataset(df)
    print(f"  Dataset saved to {path}")
    print(f"  Shape: {df.shape}")
    print(f"  Raw SBP range: [{df['raw_systolic_bp'].min():.1f}, {df['raw_systolic_bp'].max():.1f}]")
    print(f"  Raw DBP range: [{df['raw_diastolic_bp'].min():.1f}, {df['raw_diastolic_bp'].max():.1f}]")

    # [2/8] Split BEFORE scaling
    print(f"\n[2/8] Splitting data (BEFORE scaling)...")
    X, raw_sbp, raw_dbp = prepare_raw_data(df)
    (X_train, X_test, raw_sbp_train, raw_sbp_test,
     raw_dbp_train, raw_dbp_test) = split_all(X, raw_sbp, raw_dbp)
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")

    # [3/8] Fit BPScaler on TRAINING data only
    print(f"\n[3/8] Fitting BPScaler on TRAINING data only...")
    scaler = BPScaler()
    scaler.fit(raw_sbp_train, raw_dbp_train)
    print(f"  {scaler}")

    # [4/8] Scale BP and classify risk
    print(f"\n[4/8] Scaling BP and classifying risk...")
    scaled_sbp_train, scaled_dbp_train = scaler.transform(raw_sbp_train, raw_dbp_train)
    scaled_sbp_test, scaled_dbp_test = scaler.transform(raw_sbp_test, raw_dbp_test)

    y_risk_train = classify_risk_array(scaled_sbp_train, scaled_dbp_train)
    y_risk_test = classify_risk_array(scaled_sbp_test, scaled_dbp_test)

    # Build a scaled DataFrame for visualization
    scaled_df = X_train.copy()
    scaled_df["systolic_bp"] = scaled_sbp_train
    scaled_df["diastolic_bp"] = scaled_dbp_train
    scaled_df["risk_category"] = y_risk_train
    print_bp_distribution(scaled_df)

    print_class_distribution(y_risk_train, "Training Set")

    # [5/8] Train classification models
    print(f"\n[5/8] Training 6 classification models...")
    trained_classifiers = train_all_models(X_train, y_risk_train)

    # [6/8] Train regression models (on RAW BP)
    print(f"\n[6/8] Training 4 regression models (on raw BP)...")
    trained_regressors = train_regression_models(X_train, raw_sbp_train, raw_dbp_train)

    # [7/8] Select best models
    print(f"\n[7/8] Selecting best models...")
    best_clf_name, best_clf, clf_scores = select_best_model(
        trained_classifiers, X_test, y_risk_test,
    )
    best_reg_name, best_reg, reg_scores = select_best_regressor(
        trained_regressors, X_test, raw_sbp_test, raw_dbp_test,
    )
    print_regression_report(reg_scores)

    # [8/8] Save and visualize
    print(f"\n[8/8] Saving artifacts and generating plots...")
    save_models(
        classifier=best_clf,
        classifier_name=best_clf_name,
        regressor=best_reg,
        regressor_name=best_reg_name,
        scaler=scaler,
        metadata_extra={
            "classifier_scores": clf_scores,
            "regressor_scores": reg_scores,
            "n_samples": n_samples,
            "training_metrics": {
                "best_classifier_f1": clf_scores[best_clf_name]["macro_f1"],
                "best_regressor_rmse": reg_scores[best_reg_name]["combined_rmse"],
                "best_regressor_sbp_rmse": reg_scores[best_reg_name]["sbp_rmse"],
                "best_regressor_dbp_rmse": reg_scores[best_reg_name]["dbp_rmse"],
            },
        },
    )

    plot_model_comparison(clf_scores)
    plot_bp_distribution(scaled_df)
    plot_correlation_matrix(scaled_df)
    plot_feature_importance(best_clf, best_clf_name)
    if "Random Forest" in trained_classifiers and best_clf_name != "Random Forest":
        plot_feature_importance(trained_classifiers["Random Forest"], "Random Forest")

    # Regression feature importance / coefficients
    print_regression_feature_importance(best_reg, best_reg_name)
    if "Random Forest Regressor" in trained_regressors and best_reg_name != "Random Forest Regressor":
        print_regression_feature_importance(
            trained_regressors["Random Forest Regressor"], "Random Forest Regressor",
        )

    print("\n" + "=" * 60)
    print(f"  {SYSTEM_NAME} v{SYSTEM_VERSION} -- TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best Classifier: {best_clf_name} (evaluation only)")
    print(f"  Best Regressor:  {best_reg_name} (main prediction)")
    print(f"  Scaler:          {scaler}")
    print(f"  Pipeline: regression -> raw BP -> scaler -> scaled BP -> risk")
    print("=" * 60)


def cmd_predict(args):
    """Make a prediction using the regression-only pipeline."""
    from models import load_all_models
    from utils import predict_full_pipeline, print_prediction, validate_input

    features = {
        "age": args.age,
        "bmi": args.bmi,
        "heart_rate": args.heart_rate,
        "sodium": args.sodium,
        "potassium": args.potassium,
        "stress_level": args.stress_level,
        "activity_level": args.activity_level,
    }

    # Validate
    is_valid, errors = validate_input(features)
    if not is_valid:
        print("  [ERROR] Invalid input:")
        for err in errors:
            print(f"    - {err}")
        sys.exit(1)

    # Load artifacts (regressor + scaler are the main path)
    regressor, scaler, classifier, metadata = load_all_models()
    print(f"  Regressor:  {metadata.get('regressor_name', '?')}")

    # Predict using central engine with metadata for uncertainty
    prediction = predict_full_pipeline(features, regressor, scaler, metadata)

    if args.json:
        print(json.dumps(prediction, indent=2))
    else:
        print_prediction(prediction)


def cmd_simulate(args):
    """Run stateful patient simulation."""
    from models import load_all_models
    from simulation import run_patient_progression

    regressor, scaler, classifier, metadata = load_all_models()
    print(f"  Regressor:  {metadata.get('regressor_name', '?')}")

    run_patient_progression(
        regressor=regressor,
        scaler=scaler,
        n_steps=args.steps,
        seed=args.seed,
        metadata=metadata,
        verbose=True,
    )


def cmd_evaluate(args):
    """Evaluate model with comprehensive metrics."""
    from config import SYSTEM_NAME
    from data import load_dataset, classify_risk_array
    from preprocessing import prepare_raw_data, split_all
    from models import load_all_models, evaluate_regression_models
    from evaluation import (
        print_classification_report,
        plot_confusion_matrix,
        plot_roc_curves,
        plot_precision_recall_per_class,
        print_misclassification_report,
        print_regression_report,
        print_regression_feature_importance,
        plot_predicted_vs_actual,
        plot_residuals,
        plot_error_vs_feature,
    )

    # Load artifacts
    regressor, scaler, classifier, metadata = load_all_models()
    clf_name = metadata.get("classifier_name", "Best Classifier")
    reg_name = metadata.get("regressor_name", "Best Regressor")

    # Load and prepare data
    df = load_dataset()
    X, raw_sbp, raw_dbp = prepare_raw_data(df)
    (X_train, X_test, raw_sbp_train, raw_sbp_test,
     raw_dbp_train, raw_dbp_test) = split_all(X, raw_sbp, raw_dbp)

    # Scale test data using the saved scaler
    scaled_sbp_test, scaled_dbp_test = scaler.transform(raw_sbp_test, raw_dbp_test)
    y_risk_test = classify_risk_array(scaled_sbp_test, scaled_dbp_test)

    print(f"\n  {SYSTEM_NAME} -- Model Evaluation")
    print(f"  Evaluating: {reg_name} (regressor, main), {clf_name} (classifier, eval only)")
    print(f"  Test samples: {len(y_risk_test)}")

    # Regression evaluation (on RAW BP)
    reg_scores = evaluate_regression_models(
        {reg_name: regressor}, X_test, raw_sbp_test, raw_dbp_test,
    )
    print_regression_report(reg_scores)

    # Regression feature importance / coefficients
    print_regression_feature_importance(regressor, reg_name)

    # Regression diagnostic plots
    plot_predicted_vs_actual(regressor, X_test, raw_sbp_test, raw_dbp_test, reg_name)
    plot_residuals(regressor, X_test, raw_sbp_test, raw_dbp_test, reg_name)
    plot_error_vs_feature(regressor, X_test, raw_sbp_test, raw_dbp_test, reg_name)

    # Classification evaluation (comparison only)
    if classifier is not None:
        print(f"\n  --- Classifier Evaluation (comparison only) ---")
        print_classification_report(classifier, X_test, y_risk_test, clf_name)
        plot_confusion_matrix(classifier, X_test, y_risk_test, clf_name)
        plot_roc_curves(classifier, X_test, y_risk_test, clf_name)
        plot_precision_recall_per_class(classifier, X_test, y_risk_test, clf_name)
        print_misclassification_report(classifier, X_test, y_risk_test)

    print("\n  Evaluation complete.")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="cardiosense",
        description=f"{SYSTEM_NAME} v{SYSTEM_VERSION} -- Interpretable BP Prediction",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # train
    train_parser = subparsers.add_parser("train", help="Train models on synthetic data")
    train_parser.add_argument(
        "--samples", "-n", type=int, default=DEFAULT_NUM_SAMPLES,
        help=f"Number of synthetic samples (default: {DEFAULT_NUM_SAMPLES})",
    )

    # predict
    predict_parser = subparsers.add_parser("predict", help="Predict BP from features")
    predict_parser.add_argument("--age", type=float, required=True)
    predict_parser.add_argument("--bmi", type=float, required=True)
    predict_parser.add_argument("--heart_rate", type=float, required=True)
    predict_parser.add_argument("--sodium", type=float, required=True)
    predict_parser.add_argument("--potassium", type=float, required=True)
    predict_parser.add_argument("--stress_level", type=float, required=True)
    predict_parser.add_argument("--activity_level", type=float, required=True)
    predict_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # simulate
    sim_parser = subparsers.add_parser("simulate", help="Run patient simulation")
    sim_parser.add_argument(
        "--steps", "-s", type=int, default=SIMULATION_DEFAULT_STEPS,
        help=f"Number of simulation steps (default: {SIMULATION_DEFAULT_STEPS})",
    )
    sim_parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible simulation",
    )

    # evaluate
    subparsers.add_parser("evaluate", help="Evaluate model and generate reports")

    return parser


def main():
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "train": cmd_train,
        "predict": cmd_predict,
        "simulate": cmd_simulate,
        "evaluate": cmd_evaluate,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
