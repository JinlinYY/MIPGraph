# Baseline models

The manuscript compares MIPGraph with eight baselines: RF, XGBoost, LightGBM,
ChemBERTa with an MLP prediction head, MPNNConcat, GCN, GAT and GraphSAGE.

Descriptor-based baselines combine molecular features and thermodynamic-condition
inputs. The molecular-language baseline uses frozen SMILES representations with
property-specific regressors. Graph baselines use the cached molecular graphs
and condition inputs. Model-specific configurations define the exact features,
architecture, optimization and checkpoint-selection settings.

Targets are natural-log-transformed and standardized using original experimental
training observations. Original validation/test labels are evaluated separately
from copied and interpolated training labels. NMAE divides each property's
log-space MAE by its training-fitted scale, followed by an equal-weight mean
over the six properties.

## Running the baselines

Use [the baseline runner](../../il_property_prediction/scripts/run_split_baselines.py)
with a fixed partition and its matching split-specific L3 inputs. The two scripts
in `scripts/` use the same entry point. Run with `--help` for input options and
see Section S6 of the Supporting Information for the experimental settings.
