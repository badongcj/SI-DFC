# SI-DFC Artifact

This repository contains the runtime, experiment configurations, workload builders, and paper assets for the SI-DFC study on mixed-criticality MoE serving.

The package includes:
- the shared completion-risk controller with coupled dispatch and fidelity-bounded rerouting
- reproduced public baselines together with two named same-budget controls, DLQ and IPQ
- dynamically isolated experiment launches with server-identity checks
- experiment configurations for representative load, overload, matched-budget, borderline-slack, hotspot-shift, and load-gradient studies
- camera-ready paper tables and figures under `paper_assets/`
- supporting summaries for contract equalization, estimator scope, and runtime overhead under `support_data/`

Repository layout:
- `server/`: serving runtime, controller logic, and simulator backend
- `workload/`: trace generation and replay utilities
- `metrics/`: metric helpers used by the analysis scripts
- `configs/`: experiment configurations
- `data/`: visible requests, hidden labels, and matched-budget variants
- `paper_assets/`: paper-facing tables, figures, and aggregate CSV files
- `support_data/`: supporting summaries used by the asset generator
- `scripts/run_experiment_suite.py`: named rerun entry point for the packaged suites
- `scripts/aggregate_raw_results.py`: aggregates raw replay logs into per-seed and suite summaries
- `scripts/generate_camera_ready_assets.py`: regenerates the paper tables and figures from the packaged CSV summaries

Main rerun commands:
```bash
python scripts/run_experiment_suite.py repr
python scripts/run_experiment_suite.py overload
python scripts/run_experiment_suite.py matched_pooled
python scripts/run_experiment_suite.py borderline
python scripts/run_experiment_suite.py hotspot
python scripts/run_experiment_suite.py load_gradient
```

Supporting runs:
```bash
python scripts/run_experiment_suite.py matched_stratified_support
python scripts/run_experiment_suite.py shift_opsheavy
python scripts/run_experiment_suite.py paired_repr
python scripts/run_experiment_suite.py paired_overload
python scripts/run_experiment_suite.py paired_matched
```

Regenerate paper assets:
```bash
python scripts/generate_camera_ready_assets.py
```

Primary paper assets:
- `paper_repr_table.tex`
- `paper_overload_table.tex`
- `paper_matched_pooled_table.tex`
- `paper_borderline_table.tex`
- `paper_hotspot_table.tex`
- `paper_paired_table.tex`
- `paper_contract_equalization_table.tex`
- `paper_calibration_table.tex`
- `paper_runtime_overhead_table.tex`
- `paper_operating_points_1x2.pdf`
- `paper_hotspot_case_study_2x2.pdf`
- `paper_calibration_scope_1x2.pdf`
