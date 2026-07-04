# External Data

This directory is intentionally empty by default.

OcuFusion runs with a built-in synthetic demo dataset and does not require private or clinical imaging data. Users may optionally place public ophthalmology datasets here manually for research experiments or local extensions.

Supported optional layout:

```text
data/external/
  fundus/
    example_fundus.png
  oct/
    example_oct.png
  metadata.csv
```

`metadata.csv` should use the same column names as the demo metadata where possible:

- `case_id`
- `fundus_path`
- `oct_path`
- `age`
- `sex`
- `visual_acuity`
- `retinal_thickness`
- `vessel_density_estimate`
- `image_quality_score`
- `signal_strength`
- `synthetic_biomarker_score`
- `risk_class`
- `ood_flag`

Relative image paths may point to `fundus/...`, `oct/...`, or project-relative paths such as `data/external/fundus/...`.

To request external data, edit `config/default.yaml`:

```yaml
dataset:
  source: external
  fallback_to_demo: true
```

If external files are missing or the metadata schema is incomplete, the Streamlit app shows a clear warning and falls back to the synthetic demo dataset when `fallback_to_demo` is enabled.

Keep governance, consent, de-identification, licensing, and institutional requirements outside this demo repository.
