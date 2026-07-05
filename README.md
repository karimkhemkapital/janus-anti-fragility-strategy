# Janus Anti-Fragility Strategy

Deterministic econophysical strategy built around a signed variance-response density operator.

The project studies asset pairs as coupled positive/negative response fields. The primitive measurement is the coefficient `beta` in the relationship between annual excess return and realized variance:

```text
R_excess,t = alpha - beta * sigma2_t + epsilon_t
```

A positive `beta` marks fragile variance drag. A negative `beta` marks the negative financial-mass state: reversed response to variance. Rolling response signs and causal variance stress are converted into constrained density fields, then compared through `H_plus2 = rho_plus - rho_minus`. A confirmed negative balance switches the executed allocation from the growth leg `R+` to the pressure leg `R-` with a one-period lag.

## Repository Contents

- `bigravity model.py` - main executable model and XLSX export pipeline.
- `janus_export_extensions.py` - diagnostics, benchmark, robustness, cost, and workbook export helpers.
- `mass.md` - financial mass doctrine: variance response, fragility, parity, signed-response pricing.
- `strat.md` - strategy narrative aligned to the signed variance-response density operator.
- `mass neg.pdf` - negative financial mass article / strategy paper.
- `jpp papers.pdf` - Janus bigravity reference material.
- `.gitignore` - excludes local caches, Python bytecode, virtual environments, and generated exports.

The reference workbook `exports/bigravity_complete_export.xlsx` is included in the repository. Additional generated exports under `exports/` remain ignored unless explicitly force-added.

## Core Mechanism

The strategy chain is:

```text
price -> return -> variance energy -> signed response
signed response + causal stress -> constrained densities
density balance -> confirmed regime -> lagged allocation -> realized hedge
```

Canonical pair experiments:

- `SPY/GLD`
- `QQQ/GLD`

`AAPL/GLD` is treated as a state-change / generalization experiment, not the canonical proof pair.

## Installation

Use Python 3.12 or a recent Python 3.x environment.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python "bigravity model.py"
```

The script downloads/loads market data, computes asset response diagnostics, builds Janus pair regimes, evaluates strategy performance, and writes the full workbook export under `exports/`.

## Data Notes

- Historical spot data drives beta, stress, density, regime, allocation, and realized hedge behavior.
- Option chains are used as a separate snapshot conservation layer for put-call parity and signed-response option diagnostics.
- The option layer and the historical spot-density switch are distinct evidentiary objects.

## Use Restrictions

This repository is not open source. See `LICENSE.md` for the full private, non-commercial use restriction.

## Disclaimer

This repository is provided for research and educational review only. It is not investment advice, financial advice, or a solicitation to trade securities or derivatives.
