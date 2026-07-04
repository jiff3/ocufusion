from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from src.utils.paths import PROJECT_ROOT, ensure_dir


try:
    import cv2
except ImportError as exc:  # pragma: no cover - exercised only when dependency is missing
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None


@dataclass(frozen=True)
class DemoGenerationConfig:
    n_cases: int = 420
    image_size: int = 224
    seed: int = 42


def _require_cv2() -> None:
    return None


def _risk_class(score: float) -> str:
    if score < 0.33:
        return "low"
    if score < 0.66:
        return "moderate"
    return "high"


def _draw_polyline(image: np.ndarray, points, color, thickness: int) -> None:
    pts = np.array(points, dtype=np.int32).reshape((-1, 2))
    if cv2 is not None:
        cv2.polylines(
            image,
            [pts.reshape((-1, 1, 2))],
            isClosed=False,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        return

    if image.ndim == 2:
        pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L")
        draw = ImageDraw.Draw(pil)
        draw.line([tuple(point) for point in pts], fill=int(color), width=thickness)
        image[:] = np.asarray(pil).astype(image.dtype)
    else:
        pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(pil)
        draw.line([tuple(point) for point in pts], fill=tuple(int(v) for v in color), width=thickness)
        image[:] = np.asarray(pil).astype(image.dtype)


def _draw_filled_circle(image: np.ndarray, center: tuple[int, int], radius: int, color) -> None:
    if cv2 is not None:
        cv2.circle(image, center, radius, color, -1, lineType=cv2.LINE_AA)
        return
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)
    cx, cy = center
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=tuple(int(v) for v in color))
    image[:] = np.asarray(pil).astype(image.dtype)


def _draw_filled_ellipse(
    image: np.ndarray,
    center: tuple[int, int],
    axes: tuple[int, int],
    angle: float,
    color,
) -> None:
    if cv2 is not None:
        cv2.ellipse(image, center, axes, angle, 0, 360, color, -1, lineType=cv2.LINE_AA)
        return

    mode = "L" if image.ndim == 2 else "RGB"
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode=mode)
    draw = ImageDraw.Draw(pil)
    cx, cy = center
    ax, ay = axes
    fill = int(color) if image.ndim == 2 else tuple(int(v) for v in color)
    draw.ellipse((cx - ax, cy - ay, cx + ax, cy + ay), fill=fill)
    image[:] = np.asarray(pil).astype(image.dtype)


def _gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1:
        return image
    if cv2 is not None:
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    mode = "L" if image.ndim == 2 else "RGB"
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode=mode)
    radius = max(0.6, kernel_size / 3.0)
    return np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=radius))).astype(image.dtype)


def _write_image(path: Path, image: np.ndarray, rgb: bool = True) -> None:
    ensure_dir(path.parent)
    if cv2 is not None:
        if image.ndim == 3 and rgb:
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(str(path), image)
        return
    mode = "L" if image.ndim == 2 else "RGB"
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode=mode).save(path)


def generate_fundus_image(
    path: Path,
    rng: np.random.Generator,
    image_size: int,
    vessel_density: float,
    abnormality_intensity: float,
    quality_score: float,
    ood_flag: bool,
) -> None:
    _require_cv2()
    h = w = image_size
    center = np.array([w // 2, h // 2])
    radius = int(image_size * 0.45)

    y, x = np.ogrid[:h, :w]
    distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    mask = distance <= radius
    radial = 1.0 - np.clip(distance / radius, 0, 1)

    if ood_flag:
        base = np.array([165, 78, 58], dtype=np.float32) + rng.normal(0, 12, size=3)
    else:
        base = np.array([190, 94, 48], dtype=np.float32) + rng.normal(0, 8, size=3)

    image = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        image[..., c] = base[c] + 48 * radial + rng.normal(0, 4, size=(h, w))
    image[~mask] = rng.normal(6, 2, size=(~mask).sum() * 3).reshape((-1, 3))
    image = np.clip(image, 0, 255).astype(np.uint8)

    disc_center = (int(center[0] + radius * 0.38 + rng.normal(0, 3)), int(center[1] - radius * 0.08 + rng.normal(0, 3)))
    disc_radius = int(radius * (0.12 + 0.02 * rng.random()))
    _draw_filled_circle(image, disc_center, disc_radius + 4, (218, 155, 93))
    _draw_filled_circle(image, disc_center, disc_radius, (238, 190, 125))

    n_main = int(np.clip(8 + vessel_density * 12 + rng.integers(-2, 3), 7, 22))
    vessel_color = (86, 28, 28)
    for branch in range(n_main):
        angle = (branch / n_main) * 2 * np.pi + rng.normal(0, 0.08)
        length = rng.uniform(radius * 0.55, radius * 1.0)
        curvature = rng.normal(0, 0.35)
        points: list[tuple[int, int]] = []
        for t in np.linspace(0, 1, 28):
            theta = angle + curvature * (t - 0.5) * t
            px = disc_center[0] + np.cos(theta) * length * t + rng.normal(0, 0.9)
            py = disc_center[1] + np.sin(theta) * length * t + rng.normal(0, 0.9)
            points.append((int(px), int(py)))
        thickness = int(np.clip(1 + vessel_density * 3 + rng.normal(0, 0.5), 1, 4))
        _draw_polyline(image, points, vessel_color, thickness)

        if rng.random() < 0.75:
            side = rng.choice([-1, 1])
            start_idx = int(rng.integers(8, 18))
            branch_points: list[tuple[int, int]] = [points[start_idx]]
            branch_angle = angle + side * rng.uniform(0.35, 0.85)
            branch_len = length * rng.uniform(0.18, 0.42)
            for t in np.linspace(0, 1, 12):
                px = points[start_idx][0] + np.cos(branch_angle) * branch_len * t + rng.normal(0, 0.6)
                py = points[start_idx][1] + np.sin(branch_angle) * branch_len * t + rng.normal(0, 0.6)
                branch_points.append((int(px), int(py)))
            _draw_polyline(image, branch_points, vessel_color, max(1, thickness - 1))

    n_patches = int(np.round(abnormality_intensity * 5))
    for _ in range(n_patches):
        angle = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(radius * 0.15, radius * 0.72)
        patch_center = (int(center[0] + r * np.cos(angle)), int(center[1] + r * np.sin(angle)))
        axes = (
            int(rng.uniform(7, 18) * (1 + abnormality_intensity)),
            int(rng.uniform(5, 14) * (1 + abnormality_intensity)),
        )
        overlay = image.copy()
        color = tuple(int(v) for v in np.clip(np.array([78, 36, 30]) + rng.normal(0, 8, 3), 0, 255))
        _draw_filled_ellipse(overlay, patch_center, axes, float(rng.uniform(0, 180)), color)
        alpha = float(np.clip(0.18 + 0.48 * abnormality_intensity, 0, 0.7))
        image = np.clip(overlay.astype(np.float32) * alpha + image.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)

    blur_kernel = int(1 + 2 * np.ceil((1 - quality_score) * 3))
    if blur_kernel > 1:
        image = _gaussian_blur(image, blur_kernel)

    noise_sd = 4 + (1 - quality_score) * 18 + (8 if ood_flag else 0)
    noise = rng.normal(0, noise_sd, image.shape)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    image[~mask] = np.clip(image[~mask] * 0.35, 0, 255)

    _write_image(path, image, rgb=True)


def generate_oct_image(
    path: Path,
    rng: np.random.Generator,
    image_size: int,
    retinal_thickness: float,
    irregularity: float,
    signal_strength: float,
    ood_flag: bool,
) -> None:
    _require_cv2()
    h = w = image_size
    x = np.arange(w)
    image = rng.normal(18, 4, size=(h, w)).astype(np.float32)

    thickness_scale = np.clip((retinal_thickness - 250) / 85, -0.9, 1.1)
    base_top = 60 + 8 * np.sin(np.linspace(0, 2 * np.pi, w) + rng.uniform(-0.6, 0.6))
    curvature = 12 * ((x - w / 2) / w) ** 2
    local = np.zeros(w, dtype=np.float32)

    for _ in range(int(1 + irregularity * 5)):
        mu = rng.uniform(30, w - 30)
        sigma = rng.uniform(8, 28)
        amp = rng.normal(0, 8 + 20 * irregularity)
        local += amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    top = base_top + curvature + local * 0.28
    layer_gap = np.array([11, 18, 16, 20, 18], dtype=np.float32) + thickness_scale * np.array([1, 4, 5, 5, 3])
    boundaries = [top]
    for gap in layer_gap:
        boundaries.append(boundaries[-1] + gap + rng.normal(0, 0.4, size=w))

    band_values = [55, 92, 42, 118, 65]
    for idx in range(len(boundaries) - 1):
        y0 = np.clip(boundaries[idx].astype(int), 0, h - 1)
        y1 = np.clip(boundaries[idx + 1].astype(int), 0, h - 1)
        for col in range(w):
            if y1[col] > y0[col]:
                image[y0[col] : y1[col], col] += band_values[idx] + rng.normal(0, 3)

    for boundary_idx, boundary in enumerate(boundaries):
        points = np.stack([x, np.clip(boundary, 0, h - 1)], axis=1).astype(np.int32)
        intensity = int(170 - boundary_idx * 12)
        _draw_polyline(image, points, intensity, thickness=1)

    if irregularity > 0.35:
        for _ in range(int(1 + irregularity * 4)):
            cx = int(rng.integers(25, w - 25))
            cy = int(np.clip(rng.normal(112, 22), 45, h - 35))
            axes = (int(rng.uniform(7, 18)), int(rng.uniform(3, 8)))
            _draw_filled_ellipse(image, (cx, cy), axes, float(rng.uniform(0, 180)), 18)

    speckle = rng.gamma(shape=1.6, scale=4.0 + irregularity * 3, size=(h, w))
    image += speckle

    if ood_flag:
        stripe_x = int(rng.integers(20, w - 20))
        image[:, stripe_x : stripe_x + 3] += 60

    blur = int(1 + 2 * np.ceil(np.clip((8.5 - signal_strength) / 3.0, 0, 2)))
    if blur > 1:
        image = _gaussian_blur(image, blur)

    image = np.clip(image, 0, 255).astype(np.uint8)
    _write_image(path, image, rgb=False)


def _make_case_table(config: DemoGenerationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    records: list[dict[str, object]] = []
    raw_scores: list[float] = []

    for idx in range(config.n_cases):
        ood_flag = bool(rng.random() < 0.055)
        age = float(np.clip(rng.normal(61, 12), 35, 88))
        if ood_flag and rng.random() < 0.45:
            age = float(np.clip(rng.normal(83, 5), 35, 95))

        sex = str(rng.choice(["F", "M"]))
        fundus_abnormality = float(np.clip(rng.beta(1.5, 5.2) + (0.22 if ood_flag else 0), 0, 1))
        oct_irregularity = float(np.clip(rng.beta(1.4, 5.5) + (0.25 if ood_flag and rng.random() < 0.7 else 0), 0, 1))

        thickness_shift = rng.normal(0, 16) + rng.choice([-1, 1]) * oct_irregularity * rng.uniform(8, 42)
        retinal_thickness = float(np.clip(260 + thickness_shift, 175, 360))
        vessel_density = float(np.clip(0.62 - 0.22 * fundus_abnormality - 0.0022 * (age - 60) + rng.normal(0, 0.055), 0.24, 0.84))
        image_quality = float(np.clip(rng.normal(0.86, 0.08) - 0.18 * fundus_abnormality - (0.12 if ood_flag else 0), 0.28, 0.99))
        signal_strength = float(np.clip(rng.normal(8.3, 0.9) - 1.2 * oct_irregularity - (1.2 if ood_flag else 0), 2.0, 10.0))
        visual_acuity = float(np.clip(1.05 - 0.0025 * (age - 45) - 0.33 * fundus_abnormality - 0.19 * oct_irregularity + rng.normal(0, 0.08), 0.18, 1.25))

        age_term = (age - 35) / 60
        thickness_term = min(abs(retinal_thickness - 260) / 85, 1.0)
        vessel_term = 1 - (vessel_density - 0.24) / 0.60
        quality_term = 1 - image_quality
        signal_term = 1 - (signal_strength - 2.0) / 8.0
        raw_score = (
            0.23 * age_term
            + 0.18 * thickness_term
            + 0.18 * vessel_term
            + 0.12 * quality_term
            + 0.16 * fundus_abnormality
            + 0.16 * oct_irregularity
            + 0.05 * signal_term
            + rng.normal(0, 0.035)
        )

        records.append(
            {
                "case_id": f"OCF_{idx:04d}",
                "fundus_path": f"data/demo/fundus/OCF_{idx:04d}_fundus.png",
                "oct_path": f"data/demo/oct/OCF_{idx:04d}_oct.png",
                "age": round(age, 1),
                "sex": sex,
                "visual_acuity": round(visual_acuity, 3),
                "retinal_thickness": round(retinal_thickness, 2),
                "vessel_density_estimate": round(vessel_density, 4),
                "image_quality_score": round(image_quality, 4),
                "signal_strength": round(signal_strength, 3),
                "fundus_abnormality_intensity": round(fundus_abnormality, 4),
                "oct_layer_irregularity": round(oct_irregularity, 4),
                "ood_flag": int(ood_flag),
            }
        )
        raw_scores.append(float(raw_score))

    raw = np.array(raw_scores, dtype=np.float32)
    min_score = float(raw.min())
    max_score = float(raw.max())
    normalized = (raw - min_score) / max(max_score - min_score, 1e-6)

    for record, score in zip(records, normalized):
        score_float = float(np.clip(score, 0, 1))
        record["synthetic_biomarker_score"] = round(score_float, 4)
        record["risk_class"] = _risk_class(score_float)

    ordered_columns = [
        "case_id",
        "fundus_path",
        "oct_path",
        "age",
        "sex",
        "visual_acuity",
        "retinal_thickness",
        "vessel_density_estimate",
        "image_quality_score",
        "signal_strength",
        "synthetic_biomarker_score",
        "risk_class",
        "ood_flag",
        "fundus_abnormality_intensity",
        "oct_layer_irregularity",
    ]
    return pd.DataFrame.from_records(records)[ordered_columns]


def generate_demo_dataset(
    output_dir: str | Path | None = None,
    n_cases: int = 420,
    image_size: int = 224,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    _require_cv2()
    demo_dir = PROJECT_ROOT / "data" / "demo" if output_dir is None else Path(output_dir).resolve()
    project_demo_dir = (PROJECT_ROOT / "data" / "demo").resolve()
    use_project_relative_paths = demo_dir == project_demo_dir
    metadata_path = demo_dir / "metadata.csv"

    if metadata_path.exists() and not overwrite:
        return metadata_path

    fundus_dir = ensure_dir(demo_dir / "fundus")
    oct_dir = ensure_dir(demo_dir / "oct")
    table = _make_case_table(DemoGenerationConfig(n_cases=n_cases, image_size=image_size, seed=seed))

    rng = np.random.default_rng(seed + 10_000)
    for row in table.itertuples(index=False):
        if use_project_relative_paths:
            fundus_path = PROJECT_ROOT / row.fundus_path
            oct_path = PROJECT_ROOT / row.oct_path
        else:
            fundus_path = fundus_dir / Path(row.fundus_path).name
            oct_path = oct_dir / Path(row.oct_path).name

        generate_fundus_image(
            path=fundus_path,
            rng=rng,
            image_size=image_size,
            vessel_density=float(row.vessel_density_estimate),
            abnormality_intensity=float(row.fundus_abnormality_intensity),
            quality_score=float(row.image_quality_score),
            ood_flag=bool(row.ood_flag),
        )
        generate_oct_image(
            path=oct_path,
            rng=rng,
            image_size=image_size,
            retinal_thickness=float(row.retinal_thickness),
            irregularity=float(row.oct_layer_irregularity),
            signal_strength=float(row.signal_strength),
            ood_flag=bool(row.ood_flag),
        )

    if not use_project_relative_paths:
        table["fundus_path"] = table["fundus_path"].apply(lambda p: f"fundus/{Path(p).name}")
        table["oct_path"] = table["oct_path"].apply(lambda p: f"oct/{Path(p).name}")

    table.to_csv(metadata_path, index=False)
    return metadata_path


def ensure_demo_dataset(project_root: str | Path = PROJECT_ROOT, n_cases: int = 420, seed: int = 42) -> Path:
    project_root = Path(project_root)
    metadata_path = project_root / "data" / "demo" / "metadata.csv"
    if metadata_path.exists():
        return metadata_path
    return generate_demo_dataset(project_root / "data" / "demo", n_cases=n_cases, seed=seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the OcuFusion synthetic demo dataset.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "demo")
    parser.add_argument("--n-cases", type=int, default=420)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = generate_demo_dataset(
        output_dir=args.output_dir,
        n_cases=args.n_cases,
        image_size=args.image_size,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(f"Wrote synthetic demo metadata to {metadata_path}")


if __name__ == "__main__":
    main()
