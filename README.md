# Federated Learning for WAPP Load Forecasting — Reproducibility Archive

Data and analysis code for:

**Heterogeneity limits federated learning for multi-national load forecasting: a
five-strategy evaluation across ten West African Power Pool grids**
Francis Boateng Agyenim, Samiuel C. Atuahene, Hilda Amarfio, Ekow Yaleh Quayson, Adwoa Kwegyiriba

Submitted to *Machine Learning with Applications*.

A controlled, five-strategy comparison of federated learning approaches for day-ahead
load forecasting across ten West African Power Pool member country grids, calibrated to
real published national statistics and spanning a sixteen-fold range in scale.

## What's here

### `code/`
- `data_gen5.py` — generates the calibrated ten-client WAPP synthetic dataset
- `windowing5.py` — windowing utilities for the shared patch-transformer input format
- `setup5.py` — shared architecture setup
- `run_local.py` — Strategy 1: local-only training
- `run_fedavg.py` — Strategy 2: standard Federated Averaging
- `run_fedprox.py` — Strategy 3: FedProx
- `run_clustered_fedavg.py` — the economic-scale clustering experiment
- `run_centralized_personalized.py` — Strategy 4 (centralized pooled) and Strategy 5
  (personalized: federated pretraining + local fine-tuning)
- `run_scarcity_sweep.py` — the 60-day data-scarcity budget sweep
- `run_multiseed_paper5.py` — the 3-seed robustness check on the Ghana local-only vs.
  FedAvg comparison
- `make_figures5.py` — generates all 8 manuscript figures
- `fl_strategies.py` — shared federated learning strategy implementations

### `data/`
Every result file the manuscript's tables and figures are drawn from:
- `result_local.npz`, `result_fedavg.npz`, `result_fedprox.npz`, `result_centralized.npz`,
  `result_personalized.npz` — per-client RMSE/MAE/MAPE and predictions for each of the
  five strategies, full-data regime (Table 1, Figure 1, Figure 2)
- `result_scarcity_sweep.npz` — the 60-day budget sweep across local-only, FedAvg, and
  personalized strategies (Table 2, Figure 4)
- `result_clustered_fedavg.npz` — the economic-scale clustering experiment (Table 3,
  Figure 5)
- `paper5_multiseed_results.npz` — the 3-seed robustness check (Table 1a)
- `paper5_full_data_results.csv` — consolidated full-data-regime results

## Verified before this was archived

Every number in the manuscript's Results section was independently recomputed directly
from these files, not just read from the manuscript and trusted. Table 1's five-strategy
comparison, the Ghana-specific per-strategy numbers, Table 1a's multi-seed check (including
an independently recomputed paired t-test), and Tables 2 and 3's full 60-client-strategy
grids all matched exactly. Three claims describing these same tables in prose — not the
tables themselves — were found to be numerically inconsistent with the data during this
verification and corrected in the manuscript: the 60-day scarcity sweep shows local-only
beating FedAvg for 9 of 10 clients, not 8; personalized federated learning underperforms
local-only at all 10 clients at that budget, not 9 with an exception at Ghana; and
clustering makes results worse for all 6 small-economy clients, not 5 of 6.

## Contact

Dr. Samiuel C. Atuahene — CSIR – Institute of Industrial Research, Accra, Ghana
