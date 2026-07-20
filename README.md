# PAGIN

PAGIN is a physics-attentive graph inference network for multi-step traffic
flow forecasting. This repository contains a publication-safe core
implementation for code review and method inspection while the manuscript is
under submission.

## Scope

Included:

- Core PAGIN model modules in `pagin/model.py`.
- Sparse adaptive graph attention over top-k traffic neighbors.
- Dynamic landmark attention for long-range spatial dependency modeling.
- Multi-scale temporal encoding and horizon self-attention.
- LWR-style traffic-flow physics residual.
- Masked traffic forecasting metrics.
- PeMS03/04/07/08 sensor metadata with longitude and latitude.
- A minimal forward-pass smoke test.

Not included at this stage:

- Full paper-tuned training scripts.
- Dataset preprocessing details beyond public sensor metadata.
- Checkpoints, prediction files, ablation runners or exact hyperparameter
  schedules.

## Installation

```bash
pip install -r requirements.txt
```

For a quick local check:

```bash
python examples/smoke_forward.py
```

Expected output is a dictionary containing `prediction_shape=(2, 32, 12)` and
a finite physics residual.

## Data Metadata

Sensor metadata files are stored under `data/lonlat/`:

- `pems03_lonlat_meta.txt`
- `pems04_lonlat_meta.txt`
- `pems07_lonlat_meta.txt`
- `pems08_lonlat_meta.txt`

The files retain the original tabular columns, including `ID`, `Latitude` and
`Longitude`, for geographic visualization and spatial error analysis.

## Minimal Usage

```python
import torch
from pagin import PAGIN, build_topk_graph

adj = torch.eye(170)
neighbor_idx, neighbor_weight = build_topk_graph(adj, top_k=8)

model = PAGIN(
    input_len=12,
    output_len=12,
    input_features=3,
    num_nodes=170,
    neighbor_idx=neighbor_idx,
    neighbor_weight=neighbor_weight,
)

x = torch.randn(4, 12, 170, 3)
y_hat = model(x)
print(y_hat.shape)  # [4, 170, 12]
```

## Citation

Citation information will be added after the paper review process.

## License

No open-source license is granted at this stage. The code is shared for
academic review and inspection only.
