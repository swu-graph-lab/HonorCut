import argparse
import numpy as np
import random
import torch

from gnn import GNN
from load_dataset import prepare_data
from train import train


def seed_all(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main(args):
    seed_all(args.seed)

    data, nx_graph = prepare_data(args)

    model = GNN(data.x.shape[1], args.ncluster)
    model.to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_rate, weight_decay=0.001)

    train(args, model, optimizer, data, nx_graph)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='arxiv',
                        help='Dataset name')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed')
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Training device")
    parser.add_argument('--lr_rate', type=float, default=0.001,
                        help='learning rate')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs to train')
    parser.add_argument('--steps', type=int, default=4,
                        help='Steps to random walk')
    parser.add_argument('--alpha', type=float, default=0.2,
                        help='With probability alpha to stop at the current node')
    parser.add_argument('--lmbda', type=float, default=5.7e-20,
                        help='Lamda')
    parser.add_argument('--ncluster', type=int, default=40,
                        help='number of cluster')
    parser.add_argument('--gamma1', type=float, default=1,
                        help='gamma1')
    parser.add_argument('--gamma2', type=float, default=1,
                        help='gamma2')
    parser.add_argument('--eta', type=float, default=0.8,
                        help='nrec eta')
    parser.add_argument('--L', type=int, default=9,
                        help='L')
    parser.add_argument('--rounds', type=int, default=50,
                        help='rounds')

    args = parser.parse_args()

    print(f"Config: {args}")
    print()

    main(args)