import dgl
import torch
import numpy as np
import networkx as nx
import os
import scipy.sparse as sp

from torch_geometric.data import Data
import torch_geometric.transforms as T


def load_external_dataset(dataset_name):
    data_dir = os.path.join('./dataset', dataset_name)

    print(f"Loading custom dataset '{dataset_name}' from {data_dir}...")

    attr_path = os.path.join(data_dir, 'attrs.npz')
    try:
        sparse_matrix = sp.load_npz(attr_path)
        x_np = sparse_matrix.toarray()

        x = torch.from_numpy(x_np).float()
        num_nodes = x.shape[0]
        print(f"  - Loaded attributes: {x.shape}")

    except Exception as e:
        print(f"Error loading {attr_path}: {e}")
        exit(1)

    edge_path = os.path.join(data_dir, 'edgelist.txt')
    try:
        edges_np = np.loadtxt(edge_path, dtype=int)

        edge_index = torch.from_numpy(edges_np.T).long()
        print(f"  - Loaded edges: {edge_index.shape[1]}")
    except Exception as e:
        print(f"Error loading {edge_path}: {e}")
        exit(1)

    label_path = os.path.join(data_dir, 'labels.txt')
    try:
        labels_np = np.loadtxt(label_path, dtype=int)

        y = torch.full((num_nodes,), -1, dtype=torch.long)

        node_indices = labels_np[:, 0]
        node_labels = labels_np[:, 1]

        valid_mask = node_indices < num_nodes
        valid_labels = torch.from_numpy(node_labels[valid_mask]).long()
        y[node_indices[valid_mask]] = valid_labels

        unique_classes = torch.unique(valid_labels)
        num_classes = len(unique_classes)

        print(f"Number of Clusters: {num_classes}")

    except Exception as e:
        print(f"Error loading {label_path}: {e}")
        exit(1)

    dataset = Data(x=x, edge_index=edge_index, y=y)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(num_nodes))
    nx_graph.add_edges_from(edges_np.tolist())

    return dataset, nx_graph


def prepare_data(args):
    print(f"Start loading {args.dataset.upper()} dataset...")

    if args.dataset.lower() in ['arxiv']:
        dataset, nx_graph = load_external_dataset(args.dataset)

        dataset = T.ToUndirected()(dataset)
        T.NormalizeFeatures(dataset)

        print("")
        return dataset, nx_graph

    if args.dataset == 'Cora':
        dataset = dgl.data.CoraGraphDataset()
    elif args.dataset == 'CiteSeer':
        dataset = dgl.data.CiteseerGraphDataset()
    elif args.dataset == 'Pubmed':
        dataset = dgl.data.PubmedGraphDataset()
    elif args.dataset == 'Physics':
        dataset = dgl.data.CoauthorPhysicsDataset()
    elif args.dataset == 'Computer':
        dataset = dgl.data.AmazonCoBuyComputerDataset()
    else:
        print("No such dataset named", args.dataset)
        exit(0)

    dgl_graph = dataset[0]

    nx_graph = dgl.to_networkx(dgl_graph, node_attrs=['feat', 'label'], edge_attrs=[])
    nx_graph = nx_graph.to_undirected()

    x = dgl_graph.ndata['feat']
    y = dgl_graph.ndata['label']

    src, dst = dgl_graph.edges()
    edge_index = torch.stack([src, dst], dim=0)

    dataset = Data(x=x,
                   edge_index=edge_index,
                   y=y)

    dataset = T.ToUndirected()(dataset)
    T.NormalizeFeatures(dataset)

    print("")

    return dataset, nx_graph