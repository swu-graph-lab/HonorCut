import torch
import time
import math
import torch.nn.functional as F

from tqdm import tqdm
from metrics import compute_all_metrics
from spectral_sparsification import SpectralSparsifier
from utils import precompute_reconstruction_target

def train(args, model, optimizer, data, nx_graph):
    def get_memory_mb(t):
        if t.is_sparse:
            indices_size = t.indices().numel() * t.indices().element_size()
            values_size = t.values().numel() * t.values().element_size()
            total_bytes = indices_size + values_size
            type_str = "Sparse"
        else:
            total_bytes = t.numel() * t.element_size()
            type_str = "Dense"

        return total_bytes / (1024 ** 2), type_str

    N = nx_graph.number_of_nodes()

    start_time = time.time()
    # W = compute_rwr_matrix(nx_graph, data, args)
    sparsifier = SpectralSparsifier(args)
    W = sparsifier.sparsify(data)
    end_time = time.time()
    cost_time = end_time - start_time
    print(f"Spend time: {cost_time:.4f} seconds")
    mem_mb, tensor_type = get_memory_mb(W)
    print(f"W ({tensor_type}) Memory usage: {mem_mb:.4f} MB")

    A = networkx_to_adj(nx_graph)

    ones = torch.ones(N, 1)
    d_W = torch.sparse.mm(W, ones).squeeze()

    degrees = [val for (node, val) in sorted(nx_graph.degree(), key=lambda x: x[0])]
    d = torch.tensor(degrees, dtype=torch.float32).unsqueeze(1)

    d_orth = torch.sparse.mm(A, ones).squeeze()

    X_hat = precompute_reconstruction_target(
        data.x,
        data.edge_index,
        L=args.L,
        eta=args.eta,
        d=args.ncluster
    )
    X_hat = X_hat.detach()

    data = data.to(args.device)
    W = W.to(args.device)
    d_W = d_W.to(args.device)
    d = d.to(args.device)
    d_orth = d_orth.to(args.device)
    X_hat = X_hat.to(args.device)

    model.train()
    print("Starting training...")

    best_acc = 0.0
    best_nmi = 0.0
    best_ari = 0.0
    best_f1 = 0.0

    with tqdm(range(args.epochs), desc="Training", unit="epoch", dynamic_ncols=True) as pbar:
        for epoch in range(args.epochs):
            optimizer.zero_grad()

            H, Y = model(data)

            l_clu = clu_loss(Y, args, W, d_W, d, d_orth)

            cos_sim = F.cosine_similarity(Y, X_hat, dim=1)
            l_nrec = torch.mean(1.0 - cos_sim) * 1000

            l_crec = cluster_reconstruction_loss(H, Y)

            loss = l_clu + args.gamma1 * l_nrec + args.gamma2 * l_crec

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()

            with torch.no_grad():
                model.eval()

                H, Y = model(data)

                acc, nmi, ari, f1 = compute_all_metrics(data.y.cpu().numpy(), Y, args)

                if acc > best_acc:
                    best_acc = acc
                if nmi > best_nmi:
                    best_nmi = nmi
                if ari > best_ari:
                    best_ari = ari
                if f1 > best_f1:
                    best_f1 = f1

                pbar.set_postfix({'Loss': f"{loss / N:.4f}"})
                tqdm.write(f"Epoch: {epoch + 1:03d} | Loss: {loss / N:.4f}")

                model.train()

    print("\n" + "=" * 50)
    print("Final Results:")
    print(f"Best ACC: {best_acc:.4f}")
    print(f"Best F1 : {best_f1:.4f}")
    print(f"Best NMI: {best_nmi:.4f}")
    print(f"Best ARI: {best_ari:.4f}")
    print("=" * 50 + "\n")

def compute_rwr_matrix(nx_graph, data, args):
    x = data.x
    x = F.normalize(x, p=2, dim=1)
    N = x.size(0)

    edges = list(nx_graph.edges())
    src = torch.tensor([u for u, v in edges], dtype=torch.long)
    dst = torch.tensor([v for u, v in edges], dtype=torch.long)

    x_src = x[src]
    x_dst = x[dst]
    sim = F.cosine_similarity(x_src, x_dst, dim=1)
    sim = (sim + 1) / 2

    indices = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    values = torch.cat([sim, sim])

    A = torch.sparse_coo_tensor(indices, values, size=(N, N))
    A = A.coalesce()

    deg = torch.sparse.sum(A, dim=1).to_dense() + 1e-8
    deg_inv = 1.0 / deg
    row = A.indices()[0]
    values_rw = deg_inv[row] * A.values()
    P = torch.sparse_coo_tensor(A.indices(), values_rw, size=(N, N)).coalesce()

    P_rw = args.alpha * torch.eye(N)
    P_power = torch.eye(N)

    for t in range(1, args.steps):
        P_power = torch.sparse.mm(P, P_power)
        weight = args.alpha * (1 - args.alpha) ** t
        P_rw += weight * P_power

    return P_rw.to_sparse()

def networkx_to_adj(nx_graph):
    edges = list(nx_graph.edges())
    row, col = [], []
    for u, v in edges:
        row += [u, v]
        col += [v, u]
    indices = torch.tensor([row, col], dtype=torch.long)
    values = torch.ones(len(row), dtype=torch.float32)
    N = nx_graph.number_of_nodes()
    return torch.sparse_coo_tensor(indices, values, (N, N)).coalesce()

def clu_loss(H, args, W, d_W, d, d_orth):
    N, k = H.shape

    trace_DS = torch.sum(d_W.view(-1, 1) * H.pow(2))

    SH = torch.sparse.mm(W, H)
    trace_SH = torch.sum(H * SH)

    l_c = trace_DS - trace_SH

    d_sqrt = torch.sqrt(d)

    m_2 = torch.sum(d)
    sqrt_2m = torch.sqrt(m_2)

    weighted_norms = torch.norm(H * d_sqrt, p='fro', dim=0)
    sum_norms = torch.sum(weighted_norms)

    sqrt_K = math.sqrt(k)
    constant_term = 1.0 / (sqrt_K - 1.0)

    l_p = constant_term * (sqrt_K - (sum_norms / sqrt_2m))

    DH = d_orth.view(-1, 1) * H
    HT_DH = torch.matmul(H.t(), DH)

    I_k = torch.eye(k, device=args.device)
    l_p = torch.norm(HT_DH - I_k, p='fro') ** 2

    l_clu = l_c + args.lmbda * l_p

    return l_clu


def cluster_reconstruction_loss(Z, Y):
    Y_sum = torch.sum(Y, dim=0).view(-1, 1) + 1e-8
    centers_sum = torch.matmul(Y.t(), Z)
    centers = centers_sum / Y_sum

    Z_sq = torch.sum(Z.pow(2), dim=1, keepdim=True)

    C_sq = torch.sum(centers.pow(2), dim=1).unsqueeze(0)

    ZC = torch.matmul(Z, centers.t())

    dist_sq = Z_sq + C_sq - 2 * ZC

    loss_crec = torch.sum(Y * dist_sq)

    return loss_crec / Z.size(0) * 1000