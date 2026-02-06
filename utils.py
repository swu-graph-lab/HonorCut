import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree


def precompute_reconstruction_target(x, edge_index, L, eta, d):
    N = x.size(0)

    edge_index, _ = add_self_loops(edge_index, num_nodes=N)

    row, col = edge_index
    deg = degree(row, N, dtype=x.dtype)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    values = deg_inv_sqrt[row] * deg_inv_sqrt[col]

    adj_sparse = torch.sparse_coo_tensor(
        edge_index, values, (N, N)
    ).coalesce()

    bar_X = x.clone()

    current_term = x.clone()

    for i in range(1, L + 1):
        current_term = torch.sparse.mm(adj_sparse, current_term)

        bar_X += (eta ** i) * current_term

    d = min(d, x.size(1))

    U, S, Vh = torch.linalg.svd(bar_X, full_matrices=False)

    P = U[:, :d]
    Q = torch.diag(S[:d])

    X_hat = torch.mm(P, Q)

    return X_hat

def get_label(inputs, capacity, mode='euclidean', threshold=1e-4, device='cuda'):
    inputs = inputs.to(device)

    N, dim = inputs.shape

    seed_indices = torch.randperm(N)[:capacity]
    anchors = inputs[seed_indices]

    last_anchors = anchors.clone()

    for step in range(100):
        if mode == 'euclidean':
            divergence = torch.cdist(inputs, anchors)
        elif mode == 'cosine':
            input_n = F.normalize(inputs, dim=1)
            anchor_n = F.normalize(anchors, dim=1)
            divergence = 1 - torch.mm(input_n, anchor_n.t())

        tags = torch.argmin(divergence, dim=1)

        next_anchors = torch.zeros_like(anchors)

        for i in range(capacity):
            selection_mask = (tags == i)

            if selection_mask.sum() > 0:
                next_anchors[i] = inputs[selection_mask].mean(dim=0)
            else:
                random_pick = torch.randint(0, N, (1,))
                next_anchors[i] = inputs[random_pick]

        drift = torch.norm(next_anchors - last_anchors)
        if drift < threshold:
            break

        anchors = next_anchors
        last_anchors = anchors.clone()

    return tags, anchors
