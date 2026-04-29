import dgl
import torch
import numpy as np
import networkx as nx
import os
import scipy.sparse as sp

from torch_geometric.data import Data

try:
    from ogb.nodeproppred import DglNodePropPredDataset
except ImportError:
    DglNodePropPredDataset = None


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
        with open(label_path, 'r') as f:
            lines = f.readlines()

        parsed_data = []
        max_label = -1
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            node_id = int(parts[0])
            labels = [int(lbl) for lbl in parts[1:]]
            parsed_data.append((node_id, labels))

            if labels:
                max_label = max(max_label, max(labels))

        num_classes = max_label + 1
        print(f"  - Detected Multi-label format. Number of Classes: {num_classes}")

        y = torch.zeros((num_nodes, num_classes), dtype=torch.float)
        for node_id, labels in parsed_data:
            if node_id < num_nodes:
                y[node_id, labels] = 1.0

        print(f"  - Loaded labels shape: {y.shape}")

    except Exception as e:
        print(f"Error loading {label_path}: {e}")
        exit(1)

    dataset = Data(x=x, edge_index=edge_index, y=y)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(num_nodes))
    nx_graph.add_edges_from(edges_np.tolist())

    return dataset, nx_graph


def DataLoader(name):
    name = name.lower()
    print(f"Loading {name} dataset...")

    if name in ['cora', 'citeseer', 'pubmed']:
        dataset = dgl.data.CitationGraphDataset(name)
        g = dataset[0]
        g = dgl.to_bidirected(g, copy_ndata=True)
        x = g.ndata['feat']
        y = g.ndata['label']
        u, v = g.edges()
        edge_index = torch.stack([u, v], dim=0)

        data = Data(x=x, edge_index=edge_index, y=y)
        return data

    elif name == 'computer':
        dataset = dgl.data.AmazonCoBuyComputerDataset()
        g = dataset[0]
        g = dgl.to_bidirected(g, copy_ndata=True)
        x = g.ndata['feat']
        y = g.ndata['label']
        u, v = g.edges()
        edge_index = torch.stack([u, v], dim=0)
        data = Data(x=x, edge_index=edge_index, y=y)
        return data

    elif name == 'physics':
        dataset = dgl.data.CoauthorPhysicsDataset()
        g = dataset[0]
        g = dgl.to_bidirected(g, copy_ndata=True)
        x = g.ndata['feat']
        y = g.ndata['label']
        u, v = g.edges()
        edge_index = torch.stack([u, v], dim=0)
        data = Data(x=x, edge_index=edge_index, y=y)
        return data


    elif name == 'arxiv':
        if DglNodePropPredDataset is None:
            raise ImportError("Please install ogb: `pip install ogb`")
        print("Loading OGBN-Arxiv via OGB official loader...")
        dataset_ogb = DglNodePropPredDataset(name='ogbn-arxiv', root='./dataset')
        dgl_graph, labels = dataset_ogb[0]
        x = dgl_graph.ndata.get('feat')
        y = labels.squeeze()
        src, dst = dgl_graph.edges()
        edge_index = torch.stack([src, dst], dim=0)
        del dgl_graph
        del dataset_ogb
        data = Data(x=x, edge_index=edge_index, y=y)
        return data

    else:
        raise ValueError(f"Dataset {name} not supported.")


def prepare_data(args):
    data = DataLoader(args.dataset)

    edges = data.edge_index.t().numpy()
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(data.num_nodes))
    nx_graph.add_edges_from(edges)

    return data, nx_graph