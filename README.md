# HonorCut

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
source activate your_env_name
```
5. Install **Pytorch** with version 1.13.0 or later, and install **torch-geometric** with version 2.2.0.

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

## Example
```
Config: Namespace(L=7, alpha=0.2, dataset='Pubmed', device='cuda:0', epochs=100, eta=0.4, gamma1=0.2, gamma2=0.2, lmbda=1e-06, lr_rate=0.001, ncluster=3, rounds=100, seed=42, steps=7)

Start loading PUBMED dataset...
  NumNodes: 19717
  NumEdges: 88651
  NumFeats: 500
  NumClasses: 3
  NumTrainingSamples: 60
  NumValidationSamples: 500
  NumTestSamples: 1000
Done loading data from cached files.

Starting Spectral Sparsification ...
  - Number of sampling paths: 4432500
Spend time: 10.6184 seconds
W (Sparse) Memory usage: 46.3028 MB

Starting training...
Epoch: 001 | Loss: 0.4421                                       
Epoch: 002 | Loss: 0.3924                                       
Epoch: 003 | Loss: 0.3671                                       
Epoch: 004 | Loss: 0.3106                                       
Epoch: 005 | Loss: 0.3080                                       
...                                   
Epoch: 095 | Loss: 0.2109                                       
Epoch: 096 | Loss: 0.2290                                       
Epoch: 097 | Loss: 0.2254                                       
Epoch: 098 | Loss: 0.2087                                       
Epoch: 099 | Loss: 0.2114                                       
Epoch: 100 | Loss: 0.2159                                       
Training: 100%|█| 100/100 [00:09<00:00, 10.29epoch/s, Loss=0.215

==================================================
Final Results:
Best ACC: 0.7041
Best F1 : 0.7020
Best NMI: 0.3316
Best ARI: 0.3315
==================================================
```