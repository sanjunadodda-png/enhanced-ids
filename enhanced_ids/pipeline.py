"""End-to-end training, evaluation, charts, and SHAP explanation output."""

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from enhanced_ids.data import load_binary_dataset
from enhanced_ids.network import build_classifier
from enhanced_ids.optimizers import AntLionOptimizer, MVOFeatureSelector
from enhanced_ids.preprocessing import MeanRangePreprocessor

# TensorFlow's retracing and deprecation messages are non-fatal. Keep its
# logger quiet so that the actual training progress is easier to follow.
tf.get_logger().setLevel("ERROR")


def _decode_hyperparameters(vector: np.ndarray) -> dict[str, float | int]:
    filter_options = (16, 32, 64)
    unit_options = (16, 32, 64)
    filter_index = min(int(vector[0] * len(filter_options)), len(filter_options) - 1)
    unit_index = min(int(vector[1] * len(unit_options)), len(unit_options) - 1)
    return {
        "filters": filter_options[filter_index],
        "gru_units": unit_options[unit_index],
        "dropout": float(0.05 + 0.25 * vector[2]),
        "learning_rate": float(10 ** (-4.0 + 1.3 * vector[3])),
    }


def _plot_history(history, output_dir: Path) -> None:
    values = history.history
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(values.get("accuracy", []), label="Training")
    axes[0].plot(values.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(values.get("loss", []), label="Training")
    axes[1].plot(values.get("val_loss", []), label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary cross-entropy")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(figure)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Test-set confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def _normalise_shap_values(values: object) -> np.ndarray:
    if isinstance(values, list):
        values = values[0]
    array = np.asarray(values)
    while array.ndim > 2:
        singleton_axes = tuple(
            axis for axis in range(2, array.ndim) if array.shape[axis] == 1
        )
        if not singleton_axes:
            raise ValueError(
                f"Cannot reduce SHAP output with shape {array.shape} to a "
                "single-output feature table."
            )
        array = np.squeeze(array, axis=singleton_axes)
    return array


def _save_shap_summary(
    model: tf.keras.Model,
    x_train: np.ndarray,
    x_test: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    seed: int,
) -> None:
    import shap

    rng = np.random.default_rng(seed)
    background_count = min(20, len(x_train))
    explanation_count = min(12, len(x_test))
    background_indices = rng.choice(
        len(x_train), background_count, replace=False
    )
    explain_indices = rng.choice(
        len(x_test), explanation_count, replace=False
    )
    background = x_train[background_indices]
    examples = x_test[explain_indices]
    two_dimensional_examples = examples.reshape(len(examples), -1)
    background_2d = background.reshape(len(background), -1)

    # KernelExplainer is model-agnostic and accepts the tabular feature matrix
    # directly. It avoids Keras input-structure warnings from GradientExplainer.
    def predict_from_features(values: np.ndarray) -> np.ndarray:
        model_input = tf.convert_to_tensor(
            np.asarray(values, dtype=np.float32)[..., None]
        )
        prediction = model(model_input, training=False)
        return prediction.numpy().reshape(-1)

    explainer = shap.KernelExplainer(
        predict_from_features,
        background_2d,
    )
    shap_values = _normalise_shap_values(
        explainer.shap_values(
            two_dimensional_examples,
            nsamples=100,
        )
    )

    if shap_values.ndim != 2:
        raise ValueError(
            f"Expected SHAP values as a 2D table; received shape "
            f"{shap_values.shape}."
        )
    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP returned {shap_values.shape[1]} feature values, but the "
            f"model has {len(feature_names)} feature names."
        )

    # Draw the global SHAP importance chart directly. This avoids a
    # summary_plot compatibility issue seen with some NumPy/SHAP versions.
    importance = np.nan_to_num(
        np.mean(np.abs(shap_values), axis=0),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    display_count = min(20, len(feature_names))
    top_indices = np.argsort(importance)[-display_count:]
    figure_height = max(5.0, 0.35 * display_count)
    figure, axis = plt.subplots(figsize=(10, figure_height))
    axis.barh(
        np.asarray(feature_names)[top_indices],
        importance[top_indices],
        color="#20a486",
    )
    axis.set_xlabel("Mean absolute SHAP value")
    axis.set_title("Global SHAP feature importance")
    figure.tight_layout()
    figure.savefig(output_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_metrics(
    output_dir: Path,
    y_test: np.ndarray,
    predictions: np.ndarray,
    selected_features: list[str],
    details: dict,
) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, predictions)),
        "kappa": float(cohen_kappa_score(y_test, predictions)),
    }
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0,
        digits=4,
    )
    (output_dir / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )
    result = {
        **details,
        "metrics": metrics,
        "selected_features": selected_features,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return metrics


def run_experiment(args) -> Path:
    """Run the complete data-to-results workflow."""
    tf.keras.utils.set_random_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Reading data files...")
    x_raw, y = load_binary_dataset(
        source=args.data,
        label_column=args.label_column,
        max_rows=args.max_rows,
        seed=args.seed,
    )
    class_counts = {
        "normal": int((y == 0).sum()),
        "anomaly": int((y == 1).sum()),
    }
    print(
        f"Loaded {len(y):,} rows: "
        f"{class_counts['normal']:,} normal, "
        f"{class_counts['anomaly']:,} anomaly."
    )

    x_train_raw, x_remaining_raw, y_train, y_remaining = train_test_split(
        x_raw,
        y,
        test_size=0.30,
        random_state=args.seed,
        stratify=y,
    )
    x_valid_raw, x_test_raw, y_valid, y_test = train_test_split(
        x_remaining_raw,
        y_remaining,
        test_size=0.50,
        random_state=args.seed,
        stratify=y_remaining,
    )

    preprocessor = MeanRangePreprocessor()
    x_train = preprocessor.fit_transform(x_train_raw)
    x_valid = preprocessor.transform(x_valid_raw)
    x_test = preprocessor.transform(x_test_raw)

    print("Selecting features with MVO...")
    selector = MVOFeatureSelector(
        population_size=args.mvo_population,
        iterations=args.mvo_iterations,
        seed=args.seed,
        target_features=args.mvo_feature_count,
    )
    selector.fit(x_train, y_train.to_numpy(), x_valid, y_valid.to_numpy())
    feature_mask = selector.get_support()
    feature_names = preprocessor.get_feature_names()
    selected_features = [
        name for name, selected in zip(feature_names, feature_mask) if selected
    ]
    x_train = x_train[:, feature_mask]
    x_valid = x_valid[:, feature_mask]
    x_test = x_test[:, feature_mask]
    print(f"MVO selected {len(selected_features)} features.")

    # Small, fixed subsets keep each ALO candidate evaluation manageable.
    rng = np.random.default_rng(args.seed)
    tune_train_count = min(8_000, len(x_train))
    tune_valid_count = min(3_000, len(x_valid))
    tune_train_indices = rng.choice(
        len(x_train), tune_train_count, replace=False
    )
    tune_valid_indices = rng.choice(
        len(x_valid), tune_valid_count, replace=False
    )
    x_tune_train = x_train[tune_train_indices, :, None]
    y_tune_train = y_train.to_numpy()[tune_train_indices]
    x_tune_valid = x_valid[tune_valid_indices, :, None]
    y_tune_valid = y_valid.to_numpy()[tune_valid_indices]

    print("Tuning CNN-BiGRU-attention settings with ALO...")

    def objective(vector: np.ndarray) -> float:
        settings = _decode_hyperparameters(vector)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        candidate = build_classifier(
            feature_count=x_train.shape[1],
            **settings,
        )
        candidate.fit(
            x_tune_train,
            y_tune_train,
            validation_data=(x_tune_valid, y_tune_valid),
            epochs=args.tuning_epochs,
            batch_size=256,
            verbose=0,
        )
        probability = (
            candidate(
                tf.convert_to_tensor(x_tune_valid),
                training=False,
            )
            .numpy()
            .reshape(-1)
        )
        prediction = (probability >= 0.5).astype(np.int8)
        return 1.0 - accuracy_score(y_tune_valid, prediction)

    tuner = AntLionOptimizer(
        population_size=args.alo_population,
        iterations=args.alo_iterations,
        seed=args.seed,
    )
    best_vector, best_error = tuner.search(objective)
    best_settings = _decode_hyperparameters(best_vector)
    print(
        "ALO selected "
        f"{best_settings}; validation error={best_error:.4f}."
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)
    model = build_classifier(
        feature_count=x_train.shape[1],
        **best_settings,
    )
    callbacks = []
    if not args.no_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                # Let long runs continue through plateaus. Use
                # --no-early-stopping for a fixed-epoch paper comparison.
                patience=max(6, min(50, args.epochs // 10)),
                restore_best_weights=True,
            )
        )
    print("Training the final model...")
    history = model.fit(
        x_train[:, :, None],
        y_train.to_numpy(),
        validation_data=(x_valid[:, :, None], y_valid.to_numpy()),
        epochs=args.epochs,
        batch_size=256,
        callbacks=callbacks,
        verbose=2,
    )

    probabilities = model.predict(
        x_test[:, :, None],
        batch_size=512,
        verbose=0,
    ).reshape(-1)
    predictions = (probabilities >= 0.5).astype(np.int8)

    details = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_source": str(args.data),
        "rows_used": int(len(y)),
        "class_counts": class_counts,
        "split": {
            "training_rows": int(len(y_train)),
            "validation_rows": int(len(y_valid)),
            "test_rows": int(len(y_test)),
        },
        "features_before_mvo": int(len(feature_names)),
        "features_after_mvo": int(len(selected_features)),
        "mvo_target_features": args.mvo_feature_count,
        "mvo_fitness": float(selector.best_fitness_),
        "alo_validation_error": float(best_error),
        "alo_hyperparameters": best_settings,
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(len(history.history.get("loss", []))),
    }
    metrics = _write_metrics(
        output_dir,
        y_test.to_numpy(),
        predictions,
        selected_features,
        details,
    )
    _plot_history(history, output_dir)
    _plot_confusion_matrix(y_test.to_numpy(), predictions, output_dir)
    model.save(output_dir / "ids_model.keras")
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_mask": feature_mask,
            "selected_features": selected_features,
            "normal_label": 0,
            "anomaly_label": 1,
        },
        output_dir / "preprocessing.joblib",
    )
    (output_dir / "selected_features.txt").write_text(
        "\n".join(selected_features) + "\n",
        encoding="utf-8",
    )

    print("Creating SHAP feature explanations...")
    try:
        _save_shap_summary(
            model,
            x_train[:, :, None],
            x_test[:, :, None],
            selected_features,
            output_dir,
            args.seed,
        )
    except Exception as error:
        (output_dir / "shap_error.txt").write_text(
            f"SHAP plot could not be created: {type(error).__name__}: {error}\n",
            encoding="utf-8",
        )
        print(
            "The classifier finished, but SHAP could not create its plot. "
            f"Details are in {output_dir / 'shap_error.txt'}."
        )

    print("\nTest-set results")
    for name, value in metrics.items():
        print(f"  {name:>10}: {value:.4f}")
    print(f"\nSaved model and reports to: {output_dir.resolve()}")
    return output_dir
