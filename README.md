# AirportCapability-DAG (`p3tree`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Official `p3tree` exact bidirectional service-DAG engine, unit test suite, and statistical reproduction package for:

> **Auditable Post-Disaster Airport Capability Assessment via Exact Bidirectional Service-DAG Propagation and Reasoning Prefill**  
> Lunjun Fan, Haiming Zhang, Peng Chen, Di Wang, Wei Li, Guorui Ma  
> *State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), Wuhan University*  
> Submitted to *Advanced Engineering Informatics (AEI)* (Elsevier), 2026.

---

## Overview

Post-disaster airport capability assessment must synthesize heterogeneous, incomplete, and noisy multi-source evidence (imagery reports, NOTAMs, aviation authority bulletins) without hallucinating unsupported certainty. This repository provides:

1. **`p3tree` Exact Bidirectional Service-DAG Engine (`src/p3tree/`)**:
   - **`p3tree.engine.evaluate` & `evaluate_bidirectional`**: Performs exact joint compatible-assignment filtering over confirmed `AND` / `OR` service dependency graphs, propagating constraints both bottom-up and top-down while preserving explicit uncertainty sets (`{0, 1, 2}` for unavailable / degraded / operational), recording global conflicts without silent overwriting, and enforcing formal anti-overcommitment envelopes.
   - **`p3tree.evidence.eligible_facts`**: Audits multi-source observations for event match, exact node scope, observation interval, and publication cutoff compliance.
2. **Comprehensive Unit Test Suite (`tests/`)**:
   - Covers forward propagation, exact bidirectional joint filtering, physical/scope constraints, conflict detection, and evidence eligibility rules.
3. **Audited Statistical Reproduction (`reproducibility/`)**:
   - Replays 352 dual-model 512-token runs (`Qwen2.5-7B-Instruct-AWQ` & `DeepSeek-R1-Distill-Qwen-7B`), 96 historical 320-token runs, paired exact McNemar / 100,000-bootstrap confidence intervals, Holm-corrected significance tests, and 5-rule output-format sensitivity analyses.

---

## Quick Start

### 1. Run `p3tree` Unit Tests

```bash
pip install -e .
python -m unittest discover -s tests -v
```

### 2. Reproduce All Paper Tables & Paired Statistics (Offline CPU)

```bash
cd reproducibility
python -B replay.py results
python -B check_print.py results/replay.json
python -B history.py results/history_check.json
```

---

## Repository Structure

```text
AirportCapability-DAG/
├── pyproject.toml
├── src/
│   └── p3tree/
│       ├── __init__.py
│       ├── engine.py            # Forward & exact bidirectional DAG propagation
│       └── evidence.py          # Evidence scope & temporal eligibility checker
├── tests/
│   ├── test_engine.py           # Core propagation & conflict tests
│   ├── test_bidirectional.py    # Exact joint assignment & envelope tests
│   └── test_evidence.py         # Evidence eligibility tests
├── reproducibility/
│   ├── replay.py                # 352-run statistical & Holm-corrected replay
│   ├── check_print.py           # Cross-check against manuscript Tables 2-5
│   ├── history.py               # 320-token historical control verification
│   ├── extract.py               # Parser sensitivity extraction utility
│   ├── cases.json               # Desensitized per-query structured records
│   ├── history.json             # Historical control structured records
│   ├── tables/                  # Manuscript LaTeX tables
│   └── verified/                # Audited reference outputs & sensitivity CSV
├── requirements.txt
└── LICENSE
```

---

## Citation

```bibtex
@article{fan2026airportcapability,
  title   = {Auditable Post-Disaster Airport Capability Assessment via Exact Bidirectional Service-DAG Propagation and Reasoning Prefill},
  author  = {Fan, Lunjun and Zhang, Haiming and Chen, Peng and Wang, Di and Li, Wei and Ma, Guorui},
  journal = {Advanced Engineering Informatics (Under Review)},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
