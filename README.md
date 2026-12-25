# Towards Robust Graph Incremental Learning on Evolving Graphs

Implementation of Structural-Shift-Risk-Mitigation (SSRM), ICML 2023.

The code is adapted from [CGLB](https://github.com/QueuQ/CGLB) (CC BY-NC 4.0, see `LICENSES/CGLB-LICENSE`).
Changes: the SSRM regularizer (`Baselines/ssrm.py`, `Baselines/mmd.py`) and its integration into the
ER-GNN, GEM and TWP baselines.

> **Note (December 2026):** the code was corrected to follow the paper. The results in the paper have not
> yet been re-verified with this version.

## Get started

A CUDA GPU and Python 3.7 are required. Install the packages in `requirements.txt`.

## Running

Replace `ergnn` with `gem` or `twp` for the other host methods, and `Arxiv-CL` with `Reddit-CL` or
`CoraFull-CL` for the other datasets.

```
# host method without SSRM
python train.py --dataset Arxiv-CL --method ergnn --backbone GCN --gpu 0

# host method with SSRM
python train.py --dataset Arxiv-CL --method ergnn --backbone GCN --gpu 0 --SSRM True

# reference points
python train.py --dataset Arxiv-CL --method bare --backbone GCN --gpu 0
python train.py --dataset Arxiv-CL --method joint --backbone GCN --gpu 0
```

By default every command searches the hyper-parameter grid of Table 4 and repeats each setting 5 times.
Pass single values to run one setting, for example `--ergnn_args "budget:100;d:0.5;sampler:CM" --repeats 1`.

## SSRM

| Option | Default | Term |
|---|---|---|
| `--ssrm_alpha` | 0.1 | MMD² between old vertices on the previous graph and new vertices |
| `--ssrm_beta` | 0.5 | MMD² between old vertices on the previous graph and on the current graph |
| `--ssrm_samples` | 256 | vertices sampled per iteration for each MMD |

The names follow Algorithm 1; Eq. 3 of the paper swaps alpha and beta. The paper does not give the sample
size, so 256 is a choice.
