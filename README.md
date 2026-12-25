# Towards Robust Graph Incremental Learning on Evolving Graphs

Implementation of Structural-Shift-Risk-Mitigation (SSRM), ICML 2023.

The code is adapted from [CGLB](https://github.com/QueuQ/CGLB) (CC BY-NC 4.0, see `LICENSES/CGLB-LICENSE`).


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


