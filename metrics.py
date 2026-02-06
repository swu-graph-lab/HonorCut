import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, accuracy_score, normalized_mutual_info_score, adjusted_rand_score
from utils import get_label


def best_map(true_labels, pred_labels):
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)

    D = max(pred_labels.max(), true_labels.max()) + 1
    cost_matrix = np.zeros((D, D), dtype=int)

    for i in range(pred_labels.size):
        cost_matrix[pred_labels[i], true_labels[i]] += 1

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    label_mapping = dict(zip(row_ind, col_ind))

    mapped_preds = np.vectorize(label_mapping.get)(pred_labels)
    return mapped_preds


def compute_all_metrics(true_labels, Y, args):
    pred_labels_tensor, centroids = get_label(Y, capacity=args.ncluster, device=args.device)
    pred_labels = pred_labels_tensor.cpu().numpy()

    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy()

    nmi = normalized_mutual_info_score(true_labels, pred_labels)
    ari = adjusted_rand_score(true_labels, pred_labels)

    mapped_preds = best_map(true_labels, pred_labels)

    acc = accuracy_score(true_labels, mapped_preds)

    f1_macro = f1_score(true_labels, mapped_preds, average='macro')

    return acc, nmi, ari, f1_macro