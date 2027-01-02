# additive-interaction
[![tests](https://github.com/Dagona01/additive-interaction/actions/workflows/tests.yml/badge.svg)](https://github.com/Dagona01/additive-interaction/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25899990.svg)](https://doi.org/10.5281/zenodo.25899990)

Small, dependency-light Python tool that calculates **additive interaction** measures from a logistic regression: **RERI** (relative excess risk due to interaction), **AP** (attributable proportion) and **SI** (synergy index), with delta-method 95% confidence intervals.

Additive interaction is the scale most relevant for public-health decisions (for example, does a second exposure add more risk than the sum of the two alone?), but many papers report only multiplicative interaction terms. This repository makes the additive calculation easy to run, test and cite.

## Install and run

```bash
pip install numpy
python -m additive_interaction data.csv --outcome severe --a hdm --b saureus --covariates age
```

Use your own CSV with numeric columns. Outcome and both exposures must be coded 0/1. Rows with missing values are dropped (complete-case analysis).

Try it on synthetic data:

```bash
python examples/make_example_data.py > examples/synthetic.csv
python -m additive_interaction examples/synthetic.csv --outcome severe --a hdm --b saureus --covariates age
```

Use as a library if you already have a fitted model from R, Stata or statsmodels:

```python
from additive_interaction import interaction_measures
res = interaction_measures(beta, covariance_matrix, i_a=1, i_b=2, i_ab=3)
```

## What is calculated

With `OR10`, `OR01`, `OR11` the odds ratios for A only, B only and both, versus neither:

- `RERI = OR11 - OR10 - OR01 + 1`
- `AP = RERI / OR11`
- `SI = (OR11 - 1) / ((OR10 - 1) + (OR01 - 1))`

No additive interaction: RERI = 0, AP = 0, SI = 1. Confidence intervals use the delta method (Hosmer and Lemeshow, 1992; Andersson et al., 2005). SI is reported only when it is defined (both main effects above 1 and a joint effect above 1).

## Tests

```bash
python -m unittest discover -s tests
```

Tests check the additive null case, the analytic gradients against numerical gradients, and recovery of known coefficients from simulated data.

## Limitations

- Odds ratios approximate risk ratios only for rare outcomes. For common outcomes use a log-binomial or Poisson model with robust variance and pass its coefficients and covariance to `interaction_measures`.
- Intervals for RERI and AP are Wald-type; bootstrap or profile intervals may be preferable in small samples.
- This is research code, not clinical software. Check results against an independent implementation before publishing.

## Development note

This project was developed with AI assistance (Claude) and reviewed by the author. Contributions, issues and corrections are welcome; please see `CONTRIBUTING.md` if present, or open an issue.

## Licence and citation

MIT licence (see `LICENSE`). Cite via `CITATION.cff`.

## References

- Hosmer DW, Lemeshow S. Confidence interval estimation of interaction. Epidemiology 1992;3:452-456.
- Andersson T, Alfredsson L, Kallberg H, Zdravkovic S, Ahlbom A. Calculating measures of biological interaction. Eur J Epidemiol 2005;20:575-579.
- Rothman KJ. Epidemiology: An Introduction. Oxford University Press.
