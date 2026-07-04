from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "outputs" / "figures" / ".matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from torch.utils.data import DataLoader

from src.data.dataset import OcuFusionDataset
from src.data.generate_demo_dataset import ensure_demo_dataset
from src.models.fusion_model import OcuFusionModel
from src.utils.paths import OUTPUTS_DIR, PROJECT_ROOT, ensure_dir


CLASS_NAMES = ["low", "moderate", "high"]
MODALITY_SETTINGS = {
    "all_modalities": [1.0, 1.0, 1.0],
    "fundus_only": [1.0, 0.0, 0.0],
    "oct_only": [0.0, 1.0, 0.0],
    "tabular_only": [0.0, 0.0, 1.0],
    "fundus_oct": [1.0, 1.0, 0.0],
    "fundus_tabular": [1.0, 0.0, 1.0],
    "oct_tabular": [0.0, 1.0, 1.0],
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def load_checkpoint_model(checkpoint_path: str | Path, device: torch.device) -> tuple[OcuFusionModel, dict[str, Any]]:
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    model_kwargs = checkpoint.get("model_kwargs", {})
    model = OcuFusionModel(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _setting_mask(setting: str, base_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
    requested = torch.tensor(MODALITY_SETTINGS[setting], dtype=base_mask.dtype, device=device)
    requested = requested.unsqueeze(0).repeat(base_mask.shape[0], 1)
    return base_mask.to(device) * requested


def collect_predictions(
    model: OcuFusionModel,
    loader: DataLoader,
    device: torch.device,
    modality_setting: str = "all_modalities",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()

    with torch.no_grad():
        for batch in loader:
            fundus = batch["fundus"].to(device)
            oct_image = batch["oct"].to(device)
            tabular = batch["tabular"].to(device)
            base_mask = batch["modality_mask"].to(device)
            mask = _setting_mask(modality_setting, base_mask, device)
            outputs = model(fundus=fundus, oct_image=oct_image, tabular=tabular, modality_mask=mask)
            scores = outputs["ocular_biomarker_risk_score"].detach().cpu().numpy()
            probabilities = outputs["risk_class_probabilities"].detach().cpu().numpy()
            confidence = outputs["confidence"].detach().cpu().numpy()
            predicted_class = probabilities.argmax(axis=1)
            true_score = batch["target_score"].detach().cpu().numpy()
            true_class = batch["risk_class"].detach().cpu().numpy()
            contributions = outputs["modality_contributions"].detach().cpu().numpy()

            for idx, case_id in enumerate(batch["case_id"]):
                rows.append(
                    {
                        "case_id": case_id,
                        "modality_setting": modality_setting,
                        "true_score": float(true_score[idx]),
                        "predicted_score": float(scores[idx]),
                        "absolute_error": float(abs(scores[idx] - true_score[idx])),
                        "true_class": int(true_class[idx]),
                        "predicted_class": int(predicted_class[idx]),
                        "confidence": float(confidence[idx]),
                        "prob_low": float(probabilities[idx, 0]),
                        "prob_moderate": float(probabilities[idx, 1]),
                        "prob_high": float(probabilities[idx, 2]),
                        "fundus_contribution": float(contributions[idx, 0]),
                        "oct_contribution": float(contributions[idx, 1]),
                        "tabular_contribution": float(contributions[idx, 2]),
                    }
                )

    return pd.DataFrame(rows)


def compute_prediction_metrics(
    predictions: pd.DataFrame,
    confidence_threshold: float = 0.50,
) -> dict[str, Any]:
    y_true = predictions["true_score"].to_numpy()
    y_pred = predictions["predicted_score"].to_numpy()
    true_class = predictions["true_class"].to_numpy()
    predicted_class = predictions["predicted_class"].to_numpy()
    confidence = predictions["confidence"].to_numpy()
    errors = predictions["absolute_error"].to_numpy()
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

    if np.std(confidence) > 1e-8 and np.std(errors) > 1e-8:
        confidence_error_corr = float(np.corrcoef(confidence, errors)[0, 1])
    else:
        confidence_error_corr = 0.0

    low_confidence = confidence < confidence_threshold
    high_confidence = ~low_confidence
    confidence_bins = pd.cut(
        predictions["confidence"],
        bins=[0.0, 0.4, 0.55, 0.7, 0.85, 1.0],
        include_lowest=True,
    )
    binned_errors = (
        predictions.assign(confidence_bin=confidence_bins)
        .groupby("confidence_bin", observed=True)["absolute_error"]
        .mean()
        .reset_index()
    )

    return {
        "regression": {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": rmse,
            "r2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        },
        "classification": {
            "accuracy": float(accuracy_score(true_class, predicted_class)),
            "balanced_accuracy": float(balanced_accuracy_score(true_class, predicted_class)),
            "macro_f1": float(f1_score(true_class, predicted_class, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(true_class, predicted_class, labels=[0, 1, 2]).tolist(),
        },
        "confidence": {
            "average_confidence": float(confidence.mean()),
            "low_confidence_threshold": confidence_threshold,
            "low_confidence_case_count": int(low_confidence.sum()),
            "low_confidence_mae": float(errors[low_confidence].mean()) if low_confidence.any() else 0.0,
            "high_confidence_mae": float(errors[high_confidence].mean()) if high_confidence.any() else 0.0,
            "confidence_error_correlation": confidence_error_corr,
            "error_by_confidence_bin": [
                {
                    "confidence_bin": str(row["confidence_bin"]),
                    "mean_absolute_error": float(row["absolute_error"]),
                }
                for _, row in binned_errors.iterrows()
            ],
        },
    }


def _plot_predicted_vs_true(predictions: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(predictions["true_score"], predictions["predicted_score"], alpha=0.75, s=36, color="#356f8c")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#4a4a4a", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("True synthetic biomarker score")
    ax.set_ylabel("Predicted score")
    ax.set_title("Predicted vs True Biomarker Score")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    arr = np.array(matrix)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Risk-Class Confusion Matrix")
    for row in range(arr.shape[0]):
        for col in range(arr.shape[1]):
            ax.text(col, row, int(arr[row, col]), ha="center", va="center", color="#17212b")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_modality_performance(robustness: dict[str, dict[str, Any]], path: Path) -> None:
    labels = list(robustness.keys())
    mae_values = [robustness[label]["regression"]["mae"] for label in labels]
    f1_values = [robustness[label]["classification"]["macro_f1"] for label in labels]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, mae_values, width, label="MAE", color="#b05f45")
    ax.bar(x + width / 2, f1_values, width, label="Macro F1", color="#4f6f8f")
    ax.set_xticks(x, [label.replace("_", "\n") for label in labels])
    ax.set_ylim(0, 1)
    ax.set_title("Modality Robustness Summary")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_confidence_vs_error(predictions: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(predictions["confidence"], predictions["absolute_error"], alpha=0.75, s=36, color="#5f8f6f")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted class confidence")
    ax.set_ylabel("Absolute score error")
    ax.set_title("Confidence vs Score Error")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_demo_case_prediction(predictions: pd.DataFrame, path: Path) -> None:
    fig = plt.figure(figsize=(8.5, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.4], hspace=0.45, wspace=0.35)
    ax_score = fig.add_subplot(grid[0, :])
    ax_probs = fig.add_subplot(grid[1, 0])
    ax_contrib = fig.add_subplot(grid[1, 1])

    if predictions.empty:
        ax_score.text(0.5, 0.5, "No prediction rows available", ha="center", va="center")
        ax_score.axis("off")
        ax_probs.axis("off")
        ax_contrib.axis("off")
    else:
        row = predictions.iloc[0]
        score = float(row["predicted_score"])
        true_score = float(row["true_score"])
        predicted_class = CLASS_NAMES[int(row["predicted_class"])]
        case_id = str(row["case_id"])

        ax_score.barh([0], [1.0], color="#e7edf1", height=0.36)
        ax_score.barh([0], [score], color="#4f6f8f", height=0.36)
        ax_score.axvline(true_score, color="#b05f45", linestyle="--", linewidth=1.5, label="Synthetic target")
        ax_score.set_xlim(0, 1)
        ax_score.set_yticks([])
        ax_score.set_xlabel("Exploratory biomarker-style score")
        ax_score.set_title(f"Demo Case Prediction: {case_id} ({predicted_class})")
        ax_score.text(min(score + 0.03, 0.92), 0, f"{score:.2f}", va="center", color="#17212b")
        ax_score.legend(loc="lower right", frameon=False)

        probabilities = [
            float(row["prob_low"]),
            float(row["prob_moderate"]),
            float(row["prob_high"]),
        ]
        ax_probs.bar(CLASS_NAMES, probabilities, color=["#5f8f6f", "#d3a54d", "#b05f45"])
        ax_probs.set_ylim(0, 1)
        ax_probs.set_ylabel("Probability")
        ax_probs.set_title("Risk-Class Probabilities")

        contributions = [
            float(row["fundus_contribution"]),
            float(row["oct_contribution"]),
            float(row["tabular_contribution"]),
        ]
        ax_contrib.bar(["fundus", "OCT", "tabular"], contributions, color=["#356f8c", "#6f5f8f", "#8f6f4f"])
        ax_contrib.set_ylim(0, 1)
        ax_contrib.set_ylabel("Contribution weight")
        ax_contrib.set_title("Modality Contribution")

    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_dataset_summary(predictions: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))

    if predictions.empty:
        for ax in axes.flatten():
            ax.text(0.5, 0.5, "No prediction rows available", ha="center", va="center")
            ax.axis("off")
    else:
        axes[0, 0].hist(predictions["true_score"], bins=12, color="#4f6f8f", alpha=0.85)
        axes[0, 0].set_title("Synthetic Score Distribution")
        axes[0, 0].set_xlabel("Synthetic biomarker score")
        axes[0, 0].set_ylabel("Cases")

        class_counts = predictions["true_class"].value_counts().reindex([0, 1, 2], fill_value=0)
        axes[0, 1].bar(CLASS_NAMES, class_counts.to_numpy(), color=["#5f8f6f", "#d3a54d", "#b05f45"])
        axes[0, 1].set_title("Risk-Class Distribution")
        axes[0, 1].set_ylabel("Cases")

        axes[1, 0].hist(predictions["confidence"], bins=12, color="#6f5f8f", alpha=0.85)
        axes[1, 0].set_title("Confidence Distribution")
        axes[1, 0].set_xlabel("Model confidence")
        axes[1, 0].set_ylabel("Cases")

        axes[1, 1].scatter(
            predictions["predicted_score"],
            predictions["absolute_error"],
            alpha=0.75,
            s=32,
            color="#b05f45",
        )
        axes[1, 1].set_title("Score Error by Prediction")
        axes[1, 1].set_xlabel("Predicted score")
        axes[1, 1].set_ylabel("Absolute error")
        axes[1, 1].set_xlim(0, 1)

    fig.suptitle("OcuFusion Demo Evaluation Summary", y=0.99)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_evaluation_figures(
    predictions: pd.DataFrame,
    all_metrics: dict[str, Any],
    robustness: dict[str, dict[str, Any]],
    figures_dir: str | Path = OUTPUTS_DIR / "figures",
) -> dict[str, str]:
    figures_dir = ensure_dir(Path(figures_dir))
    paths = {
        "predicted_vs_true": figures_dir / "predicted_vs_true_biomarker_score.png",
        "predicted_vs_true_score": figures_dir / "predicted_vs_true_score.png",
        "confusion_matrix": figures_dir / "confusion_matrix.png",
        "modality_ablation": figures_dir / "modality_ablation_performance.png",
        "modality_ablation_chart": figures_dir / "modality_ablation_chart.png",
        "confidence_vs_error": figures_dir / "confidence_vs_error.png",
        "demo_case_prediction": figures_dir / "demo_case_prediction.png",
        "dataset_summary": figures_dir / "dataset_summary.png",
    }
    _plot_predicted_vs_true(predictions, paths["predicted_vs_true"])
    _plot_predicted_vs_true(predictions, paths["predicted_vs_true_score"])
    _plot_confusion_matrix(all_metrics["classification"]["confusion_matrix"], paths["confusion_matrix"])
    _plot_modality_performance(robustness, paths["modality_ablation"])
    _plot_modality_performance(robustness, paths["modality_ablation_chart"])
    _plot_confidence_vs_error(predictions, paths["confidence_vs_error"])
    _plot_demo_case_prediction(predictions, paths["demo_case_prediction"])
    _plot_dataset_summary(predictions, paths["dataset_summary"])
    return {key: str(value) for key, value in paths.items()}


def evaluate_checkpoint(
    checkpoint_path: str | Path = OUTPUTS_DIR / "models" / "ocufusion_demo_model.pt",
    metadata_path: str | Path | None = None,
    batch_size: int = 32,
    device: str | None = None,
    confidence_threshold: float = 0.50,
    output_json: str | Path = OUTPUTS_DIR / "models" / "evaluation_metrics.json",
    figures_dir: str | Path = OUTPUTS_DIR / "figures",
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run `python -m src.models.train` first."
        )

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = load_checkpoint_model(checkpoint_path, selected_device)
    split_paths = checkpoint.get("split_paths", {})

    if metadata_path is None:
        test_split = split_paths.get("test")
        metadata_path = Path(test_split) if test_split else ensure_demo_dataset(PROJECT_ROOT)
    else:
        metadata_path = Path(metadata_path)

    dataset = OcuFusionDataset(metadata_path, PROJECT_ROOT, allow_missing=True, include_quality=False)
    loader = DataLoader(dataset, batch_size=batch_size)

    predictions = collect_predictions(model, loader, selected_device, "all_modalities")
    all_metrics = compute_prediction_metrics(predictions, confidence_threshold=confidence_threshold)

    robustness: dict[str, dict[str, Any]] = {}
    for setting in MODALITY_SETTINGS:
        setting_predictions = collect_predictions(model, loader, selected_device, setting)
        robustness[setting] = compute_prediction_metrics(
            setting_predictions,
            confidence_threshold=confidence_threshold,
        )

    output_json = Path(output_json)
    figure_paths = save_evaluation_figures(predictions, all_metrics, robustness, figures_dir=figures_dir)
    output = {
        "checkpoint_path": str(checkpoint_path),
        "metadata_path": str(metadata_path),
        "n_cases": int(len(dataset)),
        "class_names": CLASS_NAMES,
        "all_modalities": all_metrics,
        "modality_robustness": robustness,
        "figures": figure_paths,
    }

    predictions_path = output_json.parent / "evaluation_predictions.csv"
    ensure_dir(output_json.parent)
    predictions.to_csv(predictions_path, index=False)
    output["predictions_path"] = str(predictions_path)

    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(output), handle, indent=2)

    print(f"Evaluation metrics saved to {output_json}.")
    print(f"Evaluation predictions saved to {predictions_path}.")
    for label, figure_path in figure_paths.items():
        print(f"{label}: {figure_path}")

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained OcuFusion demo model.")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUTS_DIR / "models" / "ocufusion_demo_model.pt")
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument("--output-json", type=Path, default=OUTPUTS_DIR / "models" / "evaluation_metrics.json")
    parser.add_argument("--figures-dir", type=Path, default=OUTPUTS_DIR / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_path=args.metadata_path,
        batch_size=args.batch_size,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
        output_json=args.output_json,
        figures_dir=args.figures_dir,
    )
    all_metrics = metrics["all_modalities"]
    print(
        "All-modality summary: "
        f"MAE={all_metrics['regression']['mae']:.4f}, "
        f"RMSE={all_metrics['regression']['rmse']:.4f}, "
        f"accuracy={all_metrics['classification']['accuracy']:.4f}, "
        f"macro_f1={all_metrics['classification']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
