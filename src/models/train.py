from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import OcuFusionDataset, get_config, resolve_dataset_source, split_metadata
from src.models.fusion_model import OcuFusionModel
from src.utils.paths import OUTPUTS_DIR, PROJECT_ROOT, ensure_dir
from src.utils.seed import seed_everything


CLASS_NAMES = ["low", "moderate", "high"]


def _write_split(df: pd.DataFrame, path: Path) -> Path:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    return path


def _batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "fundus": batch["fundus"].to(device),
        "oct": batch["oct"].to(device),
        "tabular": batch["tabular"].to(device),
        "modality_mask": batch["modality_mask"].to(device),
        "target_score": batch["target_score"].to(device),
        "risk_class": batch["risk_class"].to(device),
    }


def _combined_loss(
    outputs: dict[str, torch.Tensor],
    target_score: torch.Tensor,
    risk_class: torch.Tensor,
    regression_loss_fn: nn.Module,
    classification_loss_fn: nn.Module,
) -> torch.Tensor:
    return regression_loss_fn(outputs["ocular_biomarker_risk_score"], target_score) + classification_loss_fn(
        outputs["risk_logits"],
        risk_class,
    )


def _classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    if not y_true:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _run_train_epoch(
    model: OcuFusionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    regression_loss_fn: nn.Module,
    classification_loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_cases = 0

    for batch in loader:
        batch_tensors = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            fundus=batch_tensors["fundus"],
            oct_image=batch_tensors["oct"],
            tabular=batch_tensors["tabular"],
            modality_mask=batch_tensors["modality_mask"],
        )
        loss = _combined_loss(
            outputs,
            batch_tensors["target_score"],
            batch_tensors["risk_class"],
            regression_loss_fn,
            classification_loss_fn,
        )
        loss.backward()
        optimizer.step()

        batch_size = int(batch_tensors["target_score"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_cases += batch_size

    return {"loss": total_loss / max(total_cases, 1)}


def _run_eval_epoch(
    model: OcuFusionModel,
    loader: DataLoader,
    regression_loss_fn: nn.Module,
    classification_loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_cases = 0
    targets: list[float] = []
    predictions: list[float] = []
    true_classes: list[int] = []
    predicted_classes: list[int] = []

    with torch.no_grad():
        for batch in loader:
            batch_tensors = _batch_to_device(batch, device)
            outputs = model(
                fundus=batch_tensors["fundus"],
                oct_image=batch_tensors["oct"],
                tabular=batch_tensors["tabular"],
                modality_mask=batch_tensors["modality_mask"],
            )
            loss = _combined_loss(
                outputs,
                batch_tensors["target_score"],
                batch_tensors["risk_class"],
                regression_loss_fn,
                classification_loss_fn,
            )

            batch_size = int(batch_tensors["target_score"].shape[0])
            total_loss += float(loss.item()) * batch_size
            total_cases += batch_size
            targets.extend(batch_tensors["target_score"].detach().cpu().tolist())
            predictions.extend(outputs["ocular_biomarker_risk_score"].detach().cpu().tolist())
            true_classes.extend(batch_tensors["risk_class"].detach().cpu().tolist())
            predicted_classes.extend(outputs["risk_logits"].argmax(dim=1).detach().cpu().tolist())

    cls_metrics = _classification_metrics(true_classes, predicted_classes)
    mae = float(mean_absolute_error(targets, predictions)) if targets else 0.0
    return {
        "loss": total_loss / max(total_cases, 1),
        "mae": mae,
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
    }


def _save_training_config(config: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def train(
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
    max_cases: int | None = None,
    drop_fundus_prob: float = 0.15,
    drop_oct_prob: float = 0.15,
    modality_dropout: bool = True,
    validation_split: float = 0.15,
    test_split: float = 0.15,
    config_path: str | Path = PROJECT_ROOT / "config" / "default.yaml",
    output_dir: str | Path | None = None,
) -> Path:
    config = get_config(config_path)
    project_config = _section(config, "project")
    dataset_config = _section(config, "dataset")
    model_config = _section(config, "model")
    outputs_config = _section(config, "outputs")

    seed = int(seed if seed is not None else project_config.get("seed", 42))
    seed_everything(seed)
    output_dir = output_dir or (PROJECT_ROOT / str(outputs_config.get("model_dir", "outputs/models")))
    output_dir = ensure_dir(Path(output_dir))
    split_dir = ensure_dir(output_dir / "splits")

    dataset_resolution = resolve_dataset_source(config_path=config_path, project_root=PROJECT_ROOT)
    metadata_path = dataset_resolution.metadata_path
    metadata = pd.read_csv(metadata_path)
    if max_cases is not None:
        metadata = metadata.sample(n=min(max_cases, len(metadata)), random_state=seed).reset_index(drop=True)

    train_fraction = max(0.05, 1.0 - float(validation_split) - float(test_split))
    train_df, val_df, test_df = split_metadata(
        metadata,
        train_frac=train_fraction,
        val_frac=float(validation_split),
        seed=seed,
    )
    train_path = _write_split(train_df, split_dir / "train.csv")
    val_path = _write_split(val_df, split_dir / "val.csv")
    test_path = _write_split(test_df, split_dir / "test.csv")

    train_loader = DataLoader(
        OcuFusionDataset(
            train_path,
            PROJECT_ROOT,
            image_size=int(dataset_config.get("image_size", 224)),
            random_modality_dropout=modality_dropout,
            drop_fundus_prob=drop_fundus_prob,
            drop_oct_prob=drop_oct_prob,
            include_quality=False,
            seed=seed,
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        OcuFusionDataset(
            val_path,
            PROJECT_ROOT,
            image_size=int(dataset_config.get("image_size", 224)),
            include_quality=False,
        ),
        batch_size=batch_size,
    )

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_kwargs = {
        "clinical_features": 7,
        "fundus_embedding_dim": int(model_config.get("fundus_embedding_dim", 128)),
        "oct_embedding_dim": int(model_config.get("oct_embedding_dim", 128)),
        "tabular_embedding_dim": int(model_config.get("tabular_embedding_dim", 64)),
        "fusion_hidden_dim": int(model_config.get("fusion_hidden_dim", 128)),
        "dropout": float(model_config.get("dropout", 0.25)),
    }
    model = OcuFusionModel(**model_kwargs).to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    regression_loss_fn = nn.SmoothL1Loss()
    classification_loss_fn = nn.CrossEntropyLoss()

    checkpoint_path = output_dir / "ocufusion_demo_model.pt"
    history_path = output_dir / "training_history.csv"
    config_path = output_dir / "training_config.yaml"
    training_config = {
        "project": "OcuFusion",
        "source_config_path": str(config_path),
        "dataset": {
            "metadata_path": str(metadata_path),
            "source": dataset_resolution.active_source,
            "demo_dir": str(dataset_config.get("demo_dir", "data/demo")),
            "external_dir": str(dataset_config.get("external_dir", "data/external")),
            "image_size": int(dataset_config.get("image_size", 224)),
            "n_cases": int(len(metadata)),
            "train_cases": int(len(train_df)),
            "validation_cases": int(len(val_df)),
            "test_cases": int(len(test_df)),
            "split_paths": {
                "train": str(train_path),
                "validation": str(val_path),
                "test": str(test_path),
            },
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "validation_split": validation_split,
            "test_split": test_split,
            "seed": seed,
            "device": str(selected_device),
            "random_modality_dropout": modality_dropout,
            "drop_fundus_prob": drop_fundus_prob,
            "drop_oct_prob": drop_oct_prob,
            "regression_loss": "SmoothL1Loss",
            "classification_loss": "CrossEntropyLoss",
        },
        "model": model_kwargs,
        "outputs": {
            "checkpoint_path": str(checkpoint_path),
            "history_path": str(history_path),
            "config_path": str(config_path),
        },
    }
    _save_training_config(training_config, config_path)

    best_val_loss = float("inf")
    best_epoch = 0
    history_rows: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = _run_train_epoch(
            model,
            train_loader,
            optimizer,
            regression_loss_fn,
            classification_loss_fn,
            selected_device,
        )
        val_metrics = _run_eval_epoch(
            model,
            val_loader,
            regression_loss_fn,
            classification_loss_fn,
            selected_device,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(history_path, index=False)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "training_config": training_config,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "history": history_rows,
                    "class_names": CLASS_NAMES,
                    "metadata_path": str(metadata_path),
                    "split_paths": {
                        "train": str(train_path),
                        "validation": str(val_path),
                        "test": str(test_path),
                    },
                },
                checkpoint_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} "
            f"val_mae={row['val_mae']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} "
            f"val_macro_f1={row['val_macro_f1']:.4f}"
        )

    print(f"Best checkpoint saved to {checkpoint_path} at epoch {best_epoch}.")
    print(f"Training history saved to {history_path}.")
    print(f"Training config saved to {config_path}.")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    config = get_config(PROJECT_ROOT / "config" / "default.yaml")
    project_config = _section(config, "project")
    training_config = _section(config, "training")
    parser = argparse.ArgumentParser(description="Train the OcuFusion demo neural model.")
    parser.add_argument("--epochs", type=int, default=int(training_config.get("epochs", 10)))
    parser.add_argument("--batch-size", type=int, default=int(training_config.get("batch_size", 32)))
    parser.add_argument("--learning-rate", type=float, default=float(training_config.get("learning_rate", 1e-3)))
    parser.add_argument("--weight-decay", type=float, default=float(training_config.get("weight_decay", 1e-4)))
    parser.add_argument("--seed", type=int, default=int(project_config.get("seed", 42)))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-cases", type=int, default=None, help="Optional smaller subset for smoke tests.")
    parser.add_argument("--drop-fundus-prob", type=float, default=float(training_config.get("drop_fundus_prob", 0.15)))
    parser.add_argument("--drop-oct-prob", type=float, default=float(training_config.get("drop_oct_prob", 0.15)))
    parser.add_argument("--validation-split", type=float, default=float(training_config.get("validation_split", 0.15)))
    parser.add_argument("--test-split", type=float, default=float(training_config.get("test_split", 0.15)))
    parser.add_argument("--no-modality-dropout", action="store_true")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        max_cases=args.max_cases,
        drop_fundus_prob=args.drop_fundus_prob,
        drop_oct_prob=args.drop_oct_prob,
        modality_dropout=not args.no_modality_dropout,
        validation_split=args.validation_split,
        test_split=args.test_split,
        config_path=args.config,
    )
    print(f"Saved checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
