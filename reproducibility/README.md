# Statistical Replay Guide (AirportCapability-DAG)

Verified offline with Python 3.11+ and NumPy. No LLM weights, GPU, or network access required.

## Run

```bash
python -B replay.py results
python -B check_print.py results/replay.json
python -B history.py results/history_check.json
```

- `cases.json`: Desensitized structured per-query records from 352 dual-model 512-token runs.
- `replay.py`: Recomputes all 20 model-method groups, 105 paired metrics, 100,000-iteration bootstrap CIs, and Holm-corrected exact McNemar p-values across 5 output-format rules.
- `check_print.py`: Cross-checks reproduced figures against manuscript Tables 2–5.
- `history.py`: Recomputes the 96 historical 320-token Task 1 control runs and 6 paired comparisons.
