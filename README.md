# HonorCut

**HonorCut: Higher-order Attributed Normalized Cut for Neural Attributed Graph Clustering**  
Quanao Li, Longlong Lin, Zeli Wang, Li Ni, Jin Zhao, Ruikun Luo, Rong-Hua Li  
**ICDE 2027 · Accepted**

[Paper record](https://icde2027.github.io/accepted-papers.html) · [BibTeX](CITATION.bib) · [Lab website](https://swu-graph-lab.github.io/#publications)

This is the SWU Graph Lab fork of the [authors' repository](https://github.com/longlonglin/HonorCut). Model code, data and experimental settings are retained from upstream. See [SOURCE.md](SOURCE.md) for the source revision.

## Requirements

To run the experiment, you need to set up the environment. The requirements are as follows:

1. Python version: Ensure that you are using Python 3.7 or later.

2. dgl version: 1.1.3

3. Create a virtual environment (optional but recommended): To avoid conflicts with other packages, it's a good practice to create a virtual environment for the project. To do so:

```

conda create -n your_env_name python=3.7

```

4. Then activate the environment:

```

conda activate your_env_name

```

5. Install **Pytorch** with version 1.13.0 or later, and install **torch-geometric** with version 2.2.0.

Additional imports used by the scripts: NumPy, SciPy, scikit-learn, tqdm, and OGB (for ogbn-arxiv). Install PyTorch/DGL builds compatible with your CUDA environment.

## Run

Execute the `main.py` file

```

python main.py --dataset Cora --lr_rate 0.001 --epochs 80 --steps 8 --alpha 0.2 --lmbda 1e-5 --ncluster 7 --gamma1 0.2 --gamma2 0.2 --eta 0.6 --L 4 --rounds 800

```

```

python main.py --dataset CiteSeer --lr_rate 0.001 --epochs 80 --steps 5 --alpha 0.25 --lmbda 5e-7 --ncluster 6 --gamma1 0.2 --gamma2 0.2 --eta 0.5 --L 4 --rounds 100

```

```

python main.py --dataset Pubmed --lr_rate 0.001 --epochs 100 --steps 7 --alpha 0.2 --lmbda 1e-6 --ncluster 3 --gamma1 0.2 --gamma2 0.2 --eta 0.4 --L 7 --rounds 100

```

```

python main.py --dataset Physics --lr_rate 0.0001 --epochs 30 --steps 4 --alpha 0.2 --lmbda 1e-08 --ncluster 5 --gamma1 0.2 --gamma2 0.2 --eta 0.8 --L 4 --rounds 100

```

```

python main.py --dataset Computer --lr_rate 0.0001 --epochs 100 --steps 2 --alpha 0.15 --lmbda 2.6e-09 --ncluster 10 --gamma1 0.001 --gamma2 0.001 --eta 0.5 --L 3 --rounds 200

```

```

python main.py --dataset arxiv --lr_rate 0.001 --epochs 30 --steps 2 --alpha 0.2 --lmbda 5.7e-20 --ncluster 40 --gamma1 1 --gamma2 1 --eta 0.8 --L 9 --rounds 50

```

## Citation

```bibtex
@inproceedings{honorcut2027,
  title = {{HonorCut: Higher-order Attributed Normalized Cut for Neural Attributed Graph Clustering}},
  author = {Li, Quanao and Lin, Longlong and Wang, Zeli and Ni, Li and Zhao, Jin and Luo, Ruikun and Li, Rong-Hua},
  year = {2027},
  booktitle = {IEEE International Conference on Data Engineering (ICDE)},
  note = {Accepted for publication},
  url = {https://icde2027.github.io/accepted-papers.html}
}
```
