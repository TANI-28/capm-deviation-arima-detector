# Release Checklist

## Functional

- [ ] Install dependencies from `requirements.txt`
- [ ] Run `pytest -q`
- [ ] Run single analysis command and confirm `portfolio_summary.csv`
- [ ] Run sweep command and confirm `outputs/sweep/parameter_sweep.csv`

## Output Quality

- [ ] Per-symbol `signals.csv` and `summary.csv` generated
- [ ] Residual and CAPM-vs-residual plots render correctly
- [ ] p-values and significance flags are present

## Documentation

- [ ] Fill README Results section with real metrics
- [ ] Add 1-2 plot screenshots (optional)
- [ ] Confirm resume bullets match implemented features

## GitHub

- [ ] Follow `GITHUB_PUSH.md` exactly
- [ ] Verify repo contains `src/`, `tests/`, `data/`, `README.md`
- [ ] Tag `v1.0.0` after first successful push
