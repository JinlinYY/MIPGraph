# Baseline models

The manuscript compares MIPGraph with eight baselines: RF, XGBoost, LightGBM,
ChemBERTa with an MLP prediction head, MPNNConcat, GCN, GAT and GraphSAGE.

Descriptor-based baselines combine molecular features and thermodynamic-condition
inputs. The molecular-language baseline uses frozen SMILES representations with
property-specific regressors. Graph baselines use the cached molecular graphs
and condition inputs. Model-specific configurations define the exact features,
architecture, optimization and checkpoint-selection settings.

The selected study uses four fixed data partitions and training seeds 0, 42 and
123. The tree-boosting configurations use LR=0.01. The selected graph baselines
use LR=0.00005, batch size 256, at most 100 epochs, and validation-based early
stopping. Keep each published configuration together with its corresponding
result; other script options represent separate experiments.

Targets are natural-log-transformed and standardized using original experimental
training observations. Original validation/test labels are evaluated separately
from copied and interpolated training labels. NMAE divides each property's
log-space MAE by its training-fitted scale, followed by an equal-weight mean
over the six properties.

## Run the submitted SI S6 baseline settings

Use `il_property_prediction/scripts/run_split_baselines.py` with the fixed
partition and its matching split-specific L3 arrays. Example from the repository
root for one partition and training seed:

```powershell
python il_property_prediction/scripts/run_split_baselines.py --cases random_il_level --seed 42 --data-dir "$PWD/experiments/reviewer_revision/outputs/prepared/random_il_level/L3" --split-path "$PWD/experiments/reviewer_revision/configs/proposed_splits/il_level_seed42.json" --models rf,xgboost,lgbm,chemberta,mpnn_concat,gcn,gat,graphsage
```

The command assumes access to the archived split-specific inputs, graph cache,
and pretrained model. Run each partition with seeds 0, 42, and 123 for the
three-seed summary. This entry point uses the six-feature condition basis,
original-label scaling, the S6 tree parameters, and per-property ChemBERTa
MLPs with frozen CLS embeddings from `DeepChem/ChemBERTa-77M-MTR`.
The two scripts in `experiments/baseline_comparison/scripts/` forward to the
same entry point and accept the same options.
