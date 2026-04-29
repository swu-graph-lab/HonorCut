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


def structural_alignment(Y, capacity, device, tau=0.15, momentum=0.99, phi=0.5):
    Y_sg = Y.detach()
    N, dim = Y_sg.shape

    Cov_Z = torch.mm(Y_sg.t(), Y_sg) + 1e-4 * torch.eye(dim, device=device)
    U_cov, S_cov, V_cov_t = torch.linalg.svd(Cov_Z)
    W_decorr = torch.mm(U_cov, torch.diag(torch.pow(S_cov + 1e-6, -0.5)))
    Z_proj = torch.mm(Y_sg, W_decorr)

    P_dist = F.softmax(Y_sg / tau, dim=1)
    Z_norm = P_dist ** 2 / (torch.sum(P_dist, dim=0, keepdim=True) + 1e-8)
    Q_target = Z_norm / torch.sum(Z_norm, dim=1, keepdim=True)

    Log_Q = torch.log(Q_target + 1e-8)
    H_entropy = -torch.sum(P_dist * Log_Q, dim=1, keepdim=True)
    Adaptive_tau = tau * torch.exp(-phi * H_entropy)

    M_eps = torch.empty_like(Q_target).normal_(mean=0, std=1e-5)
    Q_hat = F.relu(Q_target + M_eps * Adaptive_tau)
    Q_hat = Q_hat / (torch.sum(Q_hat, dim=1, keepdim=True) + 1e-8)

    init_idx = torch.randperm(N, device=device)[:capacity]
    H_manifold = Y_sg.clone()
    S_mu = H_manifold[init_idx]

    for _ in range(150):
        D_uv = torch.cdist(H_manifold, S_mu)
        Pi_k = torch.argmin(D_uv, dim=1)

        S_next = torch.zeros_like(S_mu)
        for k in range(capacity):
            idx_mask = (Pi_k == k)
            if idx_mask.any():
                S_next[k] = H_manifold[idx_mask].mean(dim=0)
            else:
                S_next[k] = H_manifold[torch.randint(0, N, (1,), device=device)]

        if torch.max(torch.abs(S_next - S_mu)) < 1e-5:
            break
        S_mu = S_next

    S_norm = F.normalize(S_mu, p=2, dim=1)
    Proto_sim = torch.mm(S_norm, S_norm.t())
    Proto_penalty = torch.sum(torch.triu(Proto_sim, diagonal=1)) * 1e-6

    Lambda_opt = torch.zeros_like(Y, device=device)
    Lambda_opt.scatter_(1, Pi_k.unsqueeze(1), 1.0)

    gamma_decay = 0.5
    Y_tilde = gamma_decay * Lambda_opt + (1 - gamma_decay) * F.relu(Q_hat - Proto_penalty)

    Y_aligned = Y_tilde / (torch.sum(Y_tilde, dim=1, keepdim=True) + 1e-8)

    return Y_aligned