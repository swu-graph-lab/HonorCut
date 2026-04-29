import torch
import torch.nn.functional as F
import dgl
from torch_geometric.utils import degree


class SpectralSparsifier:
    def __init__(self, args):
        self.args = args
        self.device = 'cpu'
        self.steps = args.steps
        self.alpha = args.alpha
        self.rounds = args.rounds

    def get_cosine_similarity_matrix(self, x, edge_index):
        x_norm = F.normalize(x, p=2, dim=-1)

        row, col = edge_index

        weights = (x_norm[row] * x_norm[col]).sum(dim=-1)

        weights = torch.clamp(weights, min=1e-10)

        N = x.size(0)

        return torch.sparse_coo_tensor(edge_index, weights, (N, N)).coalesce()

    def sparsify(self, data):
        print("Starting Spectral Sparsification ...")

        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        N = x.size(0)

        S_sparse = self.get_cosine_similarity_matrix(x, edge_index)

        S_indices = S_sparse.indices()
        S_values = S_sparse.values()

        D_S_vals = torch.zeros(N, device=self.device)
        D_S_vals.scatter_add_(0, S_indices[0], S_values)

        D_S_inv_vals = torch.zeros_like(D_S_vals)
        mask = D_S_vals > 1e-20
        D_S_inv_vals[mask] = 1.0 / D_S_vals[mask]

        T = self.steps
        l_range = torch.arange(1, T + 1, device=self.device)

        prob_l = self.alpha * (1 - self.alpha) ** l_range
        prob_l = prob_l / prob_l.sum()

        alpha_sum_scalar = sum([self.args.alpha * (1 - self.args.alpha) ** i for i in range(1, T + 1)])

        m = edge_index.size(1) // 2
        num_samples = self.rounds * m

        print(f"  - Number of sampling paths: {num_samples}")
        sampled_edge_indices = torch.randint(0, S_values.size(0), (num_samples,), device=self.device)
        u_samples = S_indices[0, sampled_edge_indices]
        v_samples = S_indices[1, sampled_edge_indices]

        omega_samples = 2.0 / S_values[sampled_edge_indices]

        l_samples = torch.multinomial(prob_l, num_samples, replacement=True) + 1

        j_samples = (torch.rand(num_samples, device=self.device) * l_samples).long() + 1

        steps_u = j_samples - 1
        steps_v = l_samples - j_samples

        g_dgl = dgl.graph((S_indices[0], S_indices[1]), num_nodes=N).to(self.device)

        g_dgl.edata['s'] = S_values

        max_l = T

        path1, _ = dgl.sampling.random_walk(g_dgl, u_samples, length=max_l, prob='s')

        path2, _ = dgl.sampling.random_walk(g_dgl, v_samples, length=max_l, prob='s')

        n0_vals = path1[torch.arange(num_samples), steps_u]
        n1_vals = path2[torch.arange(num_samples), steps_v]

        omega_total = omega_samples.clone()

        def sum_path_weights(path_tensor, step_counts):
            acc_omega = torch.zeros(num_samples, device=self.device)

            curr = path_tensor[:, 0]

            for i in range(1, max_l + 1):
                mask = i <= step_counts
                if not mask.any():
                    break

                next_node = path_tensor[:, i]

                u_active = curr[mask]
                v_active = next_node[mask]

                # =====================================================
                # 核心修复 1: 过滤掉 random_walk 产生的 -1 (死胡同 Padding)
                # =====================================================
                valid_edge_mask = (u_active >= 0) & (v_active >= 0)

                u_valid = u_active[valid_edge_mask]
                v_valid = v_active[valid_edge_mask]

                if u_valid.size(0) > 0:
                    e_ids = g_dgl.edge_ids(u_valid, v_valid)
                    s_vals = g_dgl.edata['s'][e_ids]

                    # 找到需要更新的有效样本的全局索引
                    active_indices = mask.nonzero(as_tuple=True)[0]
                    valid_indices = active_indices[valid_edge_mask]

                    acc_omega[valid_indices] += (2.0 / s_vals)
                # =====================================================

                curr = next_node

            return acc_omega

        omega_total += sum_path_weights(path1, steps_u)
        omega_total += sum_path_weights(path2, steps_v)

        omega_total = torch.clamp(omega_total, min=1e-9)

        l_total = l_samples.float()
        new_weights = (2.0 * l_total * m) / (num_samples * omega_total)

        # =====================================================
        # 核心修复 2: 防止构建稀疏矩阵时索引越界
        # 抛弃那些最终目的地停在 -1 (走到死胡同) 的无效采样边
        # =====================================================
        valid_paths = (n0_vals >= 0) & (n1_vals >= 0)
        n0_vals = n0_vals[valid_paths]
        n1_vals = n1_vals[valid_paths]
        new_weights = new_weights[valid_paths]
        # =====================================================

        new_row = n0_vals
        new_col = n1_vals

        full_row = torch.cat([new_row, new_col])
        full_col = torch.cat([new_col, new_row])
        full_weights = torch.cat([new_weights, new_weights])

        G_tilde = torch.sparse_coo_tensor(
            torch.stack([full_row, full_col]),
            full_weights,
            (N, N)
        ).coalesce()

        G_tilde_indices = G_tilde.indices()
        G_tilde_values = G_tilde.values()

        deg_tilde = torch.zeros(N, device=self.device)
        deg_tilde.scatter_add_(0, G_tilde_indices[0], G_tilde_values)

        diag_val = (self.alpha + alpha_sum_scalar) - alpha_sum_scalar * (deg_tilde * D_S_inv_vals)

        off_diag_vals = alpha_sum_scalar * D_S_inv_vals[G_tilde_indices[0]] * G_tilde_values

        diag_indices = torch.arange(N, device=self.device).repeat(2, 1)
        diag_sparse = torch.sparse_coo_tensor(diag_indices, diag_val, (N, N))

        off_diag_sparse = torch.sparse_coo_tensor(G_tilde_indices, off_diag_vals, (N, N))

        Pi_tilde = diag_sparse + off_diag_sparse
        Pi_tilde = Pi_tilde.coalesce()

        return Pi_tilde