# GECC: Scalable and Structure-free Graph Condensation with Evolving Capabilities

![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-green) [![Awesome](https://awesome.re/badge.svg)](https://awesome.re) ![Stars](https://img.shields.io/github/stars/rockcor/GECC?color=yellow)

[KDD 2026] This is the PyTorch implementation of the training-free graph condensation method with evolving capabilities.

<div align=center><img src="https://github.com/rockcor/GECC/blob/main/figs/pipeline.png" width="500" /></div>

If you find this repo helpful, please consider to star this repository and cite our research on graph condensation:

```
@inproceedings{gong2025gcnc,
  title={GECC: Scalable and Structure-free Graph Condensation with Evolving Capabilities},
  author={Shengbo Gong and Mohammad Hashemi and Juntong Ni and Carl Yang and Wei Jin},
  booktitle={Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '26)},
  year={2026}
}


@inproceedings{gong2025gcnc,
  title={{GC}4{NC}: A Benchmark Framework for Graph Condensation on Node Classification with New Insights},
  author={Shengbo Gong and Juntong Ni and Noveen Sachdeva and Carl Yang and Wei Jin},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year={2025}
}

@inproceedings{hashemi2024comprehensive,
  title={A comprehensive survey on graph reduction: sparsification, coarsening, and condensation},
  author={Hashemi, Mohammad and Gong, Shengbo and Ni, Juntong and Fan, Wenqi and Prakash, B Aditya and Jin, Wei},
  booktitle={Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence},
  pages={8058--8066},
  year={2024}
}
```

# Prepare Environments

## CUDA and PyTorch

Check [torch previous versions](https://pytorch.org/get-started/previous-versions/).
We test this repo in `torch 1.12.1` with `CUDA 11.6` and `torch 2.4.0` with `CUDA 12.1`.

## Install from requirements

`pip install -r requirements.txt`

# Download Datasets

For cora, citeseer, flickr and reddit (reddit2 in pyg), the pyg code will directly download them.
For arxiv, we use the datasets provided by [GraphSAINT](https://github.com/GraphSAINT/GraphSAINT).
Our code will automatically download all datasets.

The default path of datasets is `../../data`.

Once the datasets are downloaded, they randomly be divided into five subsets and each preserving the original class distribution except for _Ogbn-arxiv-real_, which follows the real timestamps of the publication years using `checkpoints/evolve_dataset/ogbn-arxiv/node_year.csv` file. To save the graphs of each timestamp, simply run:

- For real-world splits:
  `python split.py --dataset <dataset name> --realworld`

- Others:
  `python split.py --dataset <dataset name>`

# Reproduce Results

To reproduce the reported results in the paper (Table 2), we have provided needed scripts to re-run the experiments in `graphslim/scripts`.

First,

`cd graphlim`

1. **_Evolving_** and **_non-Evolving_** settings:

> Add any arguments to `bash run_<dataset>_evolve.sh` to reproduce both **_Evolving_** and **_non-Evolving_** setting results. This basically reproduce the results of Table 2 in the paper except the **Whole** column (last column).

As an example, for Cora dataset:

`bash run_cora_evolve.sh && bash run_cora_evolve.sh 1`

2. Whole GNN training:

To train the GNN using the whole training nodes, run:

`python run_eval.py -D <dataset> -W -G <gpu_id>`

# Acknowledgement

Some of the algorithms are referred to paper authors' implementations and other packages.

[SimGC](https://github.com/BangHonor/SimGC)

[GCOND](https://github.com/ChandlerBang/GCond)

[GEOM](https://github.com/NUS-HPC-AI-Lab/GEOM/tree/main)
