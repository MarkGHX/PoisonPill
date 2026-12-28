"""
Aggregation methods (server-side defenses) for federated learning.

Implements the 9 defense baselines evaluated in the PoisonPill paper.
See Appendix A.2 of the paper for detailed descriptions of each defense.

Methods:
    - fedavg:     Federated Averaging (McMahan et al., 2017)
    - fltrust:    FLTrust (Cao et al., 2021)
    - multikrum:  Multi-Krum (Blanchard et al., 2017)
    - bulyan:     Bulyan (Guerraoui et al., 2018)
    - median:     Coordinate-wise Median (Yin et al., 2018)
    - trim:       Trimmed Mean (Yin et al., 2018)
    - fldetector: FLDetector (Zhang et al., 2022)
    - DnC:        Divide-and-Conquer (Shejwalkar & Houmansadr, 2021)
    - flame:      FLAME (Nguyen et al., 2022)
"""

import torch
import numpy as np
import os
import pickle
from copy import deepcopy
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
import hdbscan

import poison_pill


# ---------------------------------------------------------------------------
# Helper: apply global_update to model state_dict
# ---------------------------------------------------------------------------

def _apply_global_update(global_update, net, args):
    """Apply a flattened global gradient update to the model state dict.

    Returns the updated model_dict.
    """
    idx = 0
    model_dict = deepcopy(net.state_dict())

    if args.BN:
        datalist = [model_dict[key].clone() for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        datalist = [model_dict[name].clone() for name, _ in net.named_parameters()]

    data_list = []
    for data in datalist:
        size = 1
        for item in data.shape:
            size *= item
        temp = data - args.lr * global_update[idx:(idx + size)].reshape(data.shape)
        data_list.append(temp)
        idx += size

    if args.BN:
        j = 0
        for name in model_dict.keys():
            if "num_batches_tracked" not in name:
                model_dict[name] = data_list[j]
                j += 1
    else:
        for i, (name, _) in enumerate(net.named_parameters()):
            model_dict[name] = data_list[i]

    return model_dict


def _save_global_update(global_update, args):
    """Persist the global update vector to disk.

    Saved in the run's output folder (same name as poison_pill._get_log_name),
    where the PoisonPill adaptive search check (Eq. 3) reads it.
    """
    log_name = poison_pill._get_log_name(args)
    path = os.path.join("./output", log_name, "global.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(pickle.dumps(global_update))


# ---------------------------------------------------------------------------
# 1. FedAvg
# ---------------------------------------------------------------------------

def fedavg(gradients, net, args):
    """Federated Averaging -- simple uniform average of all client gradients.

    Reference: McMahan et al., "Communication-Efficient Learning of Deep
    Networks from Decentralized Data", AISTATS 2017.
    See Appendix A.2 for its role as a no-defense baseline.
    """
    n = len(gradients)
    weights = 1.0 / n

    new_param_list = []
    for i in range(n):
        new_param_list.append(gradients[i] * weights)

    global_update = torch.sum(torch.cat(new_param_list, dim=1), dim=-1)

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 2. FLTrust
# ---------------------------------------------------------------------------

def fltrust(e, param_list, net, ctx, args):
    """FLTrust -- trust-score weighted aggregation using a server root dataset.

    The server gradient (last entry in param_list) serves as a trusted
    baseline.  Each client gradient is assigned a ReLU-clipped cosine
    similarity trust score, magnitude-normalized, and then weighted.

    Reference: Cao et al., "FLTrust: Byzantine-robust Federated Learning
    via Trust Bootstrapping", NDSS 2021.
    See Appendix A.2 for parameter choices.
    """
    n = len(param_list) - 1

    baseline = torch.squeeze(param_list[-1])
    cos_sim = []
    new_param_list = []

    for each_param_list in param_list:
        each_param_array = torch.squeeze(each_param_list)
        cs = (torch.dot(baseline, each_param_array)
              / (torch.norm(baseline) + 1e-9)
              / (torch.norm(each_param_array) + 1e-9))
        cos_sim.append(cs)

    cos_sim = torch.stack(cos_sim)[:-1]

    zero = torch.zeros(cos_sim.shape, device=cos_sim.device)
    cos_sim = torch.maximum(cos_sim, zero)

    normalized_weights = cos_sim / (torch.sum(cos_sim) + 1e-9)

    for i in range(n):
        new_param_list.append(
            param_list[i] * normalized_weights[i]
            / (torch.norm(param_list[i]) + 1e-9)
            * torch.norm(baseline)
        )

    global_update = torch.sum(torch.cat(new_param_list, dim=1), dim=-1)

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 3. Multi-Krum
# ---------------------------------------------------------------------------

def multikrum(gradients, net, args):
    """Multi-Krum -- iteratively selects gradients with smallest neighborhood
    distances until fewer than 2*f+2 remain, then averages the selected set.

    Reference: Blanchard et al., "Machine Learning with Adversaries:
    Byzantine Tolerant Gradient Descent", NeurIPS 2017.
    See Appendix A.2 for parameter choices.
    """
    n_attackers = int(args.nbyz * args.c)
    v_tran = torch.cat(gradients, dim=1)
    nusers = v_tran.shape[1]
    candidates = []
    candidate_indices = []
    remaining_updates = v_tran
    all_indices = np.arange(nusers)

    while remaining_updates.shape[1] > 2 * n_attackers + 2:
        distances = []
        for idx in range(remaining_updates.shape[1]):
            update = remaining_updates[:, idx].reshape(
                (remaining_updates[:, idx].shape[0], 1))
            distance = torch.norm((remaining_updates - update), dim=0) ** 2
            distances = (distance[:, None] if not len(distances)
                         else torch.cat((distances, distance[:, None]), dim=1))

        distances = torch.sort(distances, dim=0)[0]
        scores = torch.sum(
            distances[:remaining_updates.shape[1] - 2 - n_attackers, :], dim=0)
        indices = torch.argsort(scores)

        candidate_indices.append(all_indices[indices[0].cpu().numpy()])
        all_indices = np.delete(all_indices, indices[0].cpu().numpy())
        if not len(candidates):
            candidates = remaining_updates[:, indices[0]].reshape(
                (remaining_updates[:, indices[0]].shape[0], 1))
        else:
            candidates = torch.cat(
                (candidates,
                 remaining_updates[:, indices[0]].reshape(-1, 1)), dim=1)
        remaining_updates = torch.cat(
            (remaining_updates[:, :indices[0]],
             remaining_updates[:, indices[0] + 1:]), 1)

    global_update = torch.mean(candidates, dim=1)

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 4. Bulyan
# ---------------------------------------------------------------------------

def bulyan(gradients, net, args):
    """Bulyan -- Multi-Krum selection followed by coordinate-wise trimmed mean
    on the selected set.

    Reference: Guerraoui et al., "The Hidden Vulnerability of Distributed
    Learning in Byzantium", ICML 2018.
    See Appendix A.2 for parameter choices.
    """
    n_attackers = int(args.nbyz * args.c)
    v_tran = torch.cat(gradients, dim=1)
    nusers = v_tran.shape[1]
    candidates = []
    candidate_indices = []
    remaining_updates = v_tran
    all_indices = np.arange(nusers)

    while remaining_updates.shape[1] > 2 * n_attackers + 2:
        distances = []
        for idx in range(remaining_updates.shape[1]):
            update = remaining_updates[:, idx].reshape(
                (remaining_updates[:, idx].shape[0], 1))
            distance = torch.norm((remaining_updates - update), dim=0) ** 2
            distances = (distance[:, None] if not len(distances)
                         else torch.cat((distances, distance[:, None]), dim=1))

        distances = torch.sort(distances, dim=0)[0]
        scores = torch.sum(
            distances[:remaining_updates.shape[1] - 2 - n_attackers, :], dim=0)
        indices = torch.argsort(scores)

        candidate_indices.append(all_indices[indices[0].cpu().numpy()])
        all_indices = np.delete(all_indices, indices[0].cpu().numpy())
        if not len(candidates):
            candidates = remaining_updates[:, indices[0]].reshape(
                (remaining_updates[:, indices[0]].shape[0], 1))
        else:
            candidates = torch.cat(
                (candidates,
                 remaining_updates[:, indices[0]].reshape(-1, 1)), dim=1)
        remaining_updates = torch.cat(
            (remaining_updates[:, :indices[0]],
             remaining_updates[:, indices[0] + 1:]), 1)

    sorted_updates = torch.sort(candidates, 1)[0]
    global_update = (torch.mean(sorted_updates[:, n_attackers:-n_attackers], 1)
                     if n_attackers
                     else torch.mean(sorted_updates, 1))

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 5. Coordinate-wise Median
# ---------------------------------------------------------------------------

def median(gradients, net, args):
    """Coordinate-wise Median aggregation.

    Reference: Yin et al., "Byzantine-Robust Distributed Learning: Towards
    Optimal Statistical Rates", ICML 2018.
    See Appendix A.2 for parameter choices.
    """
    v_tran = torch.cat(gradients, dim=1)
    global_update = torch.median(v_tran, 1)[0]

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 6. Trimmed Mean
# ---------------------------------------------------------------------------

def trim(gradients, net, args):
    """Coordinate-wise Trimmed Mean aggregation.

    Sorts each coordinate across clients and removes the top and bottom
    n_attackers values before averaging.

    Reference: Yin et al., "Byzantine-Robust Distributed Learning: Towards
    Optimal Statistical Rates", ICML 2018.
    See Appendix A.2 for parameter choices.
    """
    v_tran = torch.cat(gradients, dim=1)
    n_attackers = int(args.nbyz * args.c)
    sorted_updates = torch.sort(v_tran, 1)[0]
    global_update = (torch.mean(sorted_updates[:, n_attackers:-n_attackers], 1)
                     if n_attackers
                     else torch.mean(sorted_updates, 1))

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 7. FLDetector  (requires extra state across rounds)
# ---------------------------------------------------------------------------

def _lbfgs(args, S_k_list, Y_k_list, v):
    """L-BFGS two-loop recursion for Hessian-vector product approximation.

    Used internally by FLDetector to predict expected gradients.
    """
    S_k = torch.cat(S_k_list, dim=0).reshape(S_k_list[0].shape[0], 10)
    Y_k = torch.cat(Y_k_list, dim=0).reshape(Y_k_list[0].shape[0], 10)

    S_k_time_Y_k = torch.matmul(S_k.t(), Y_k)
    S_k_time_S_k = torch.matmul(S_k.t(), S_k)
    R_k = np.triu(S_k_time_Y_k.cpu().numpy())
    L_k = S_k_time_Y_k - torch.tensor(R_k).to(S_k.device)
    sigma_k = (torch.matmul(Y_k_list[-1].t(), S_k_list[-1])
               / torch.matmul(S_k_list[-1].t(), S_k_list[-1]))
    D_k_diag = torch.diag(S_k_time_Y_k)
    upper_mat = torch.cat([sigma_k * S_k_time_S_k, L_k], dim=1)
    lower_mat = torch.cat([L_k.t(), -torch.diag(D_k_diag)], dim=1)
    mat = torch.cat([upper_mat, lower_mat], dim=0)
    mat_inv = torch.inverse(mat)

    approx_prod = sigma_k * v
    p_mat = torch.cat([torch.matmul(S_k.t(), sigma_k * v),
                        torch.matmul(Y_k.t(), v)], dim=0)
    approx_prod -= torch.matmul(
        torch.matmul(torch.cat([sigma_k * S_k, Y_k], dim=1), mat_inv), p_mat)

    return approx_prod


def _detection(score, nobyz):
    """KMeans-based binary detection: split scores into benign vs. malicious."""
    estimator = KMeans(n_clusters=2)
    estimator.fit(score.reshape(-1, 1))
    label_pred = estimator.labels_
    if np.mean(score[label_pred == 0]) < np.mean(score[label_pred == 1]):
        label_pred = 1 - label_pred
    benign_index = np.where(label_pred == 1)[0]
    return benign_index


def _detection_gap(score, nobyz):
    """Gap-statistic test to decide whether an attack is present."""
    nrefs = 10
    ks = range(1, 8)
    gaps = np.zeros(len(ks))
    gapDiff = np.zeros(len(ks) - 1)
    sdk = np.zeros(len(ks))
    smin = np.min(score)
    smax = np.max(score)
    score = (score - smin) / (smax - smin)

    for i, k in enumerate(ks):
        estimator = KMeans(n_clusters=k)
        estimator.fit(score.reshape(-1, 1))
        label_pred = estimator.labels_
        center = estimator.cluster_centers_
        Wk = np.sum([np.square(score[m] - center[label_pred[m]])
                      for m in range(len(score))])
        WkRef = np.zeros(nrefs)
        for j in range(nrefs):
            rand = np.random.uniform(0, 1, len(score))
            est = KMeans(n_clusters=k)
            est.fit(rand.reshape(-1, 1))
            lp = est.labels_
            ctr = est.cluster_centers_
            WkRef[j] = np.sum([np.square(rand[m] - ctr[lp[m]])
                                for m in range(len(rand))])
        gaps[i] = np.log(np.mean(WkRef)) - np.log(Wk)
        sdk[i] = np.sqrt((1.0 + nrefs) / nrefs) * np.std(np.log(WkRef))
        if i > 0:
            gapDiff[i - 1] = gaps[i - 1] - gaps[i] + sdk[i]

    for i in range(len(gapDiff)):
        if gapDiff[i] >= 0:
            return i + 1 != 1  # True if attack detected (k > 1)
    return False


def fldetector(e, param_list, mal_score, weight_record, grad_record,
               old_grad_list, last_weight, last_grad, net, ctx, args):
    """FLDetector -- predicts expected gradients via L-BFGS Hessian
    approximation and flags clients whose actual gradients deviate.

    Reference: Zhang et al., "FLDetector: Defending Federated Learning
    Against Model Poisoning Attacks via Detecting Malicious Clients",
    KDD 2022.
    See Appendix A.2 for parameter choices.

    Returns:
        (model_dict, mal_score, weight_record, grad_record,
         param_list, weight, global_update)
    """
    n = len(param_list)

    net_param = []
    for param in net.parameters():
        net_param.append(param.data.view(-1))
    weight = torch.cat(net_param)

    if e > 20:
        try:
            hvp = _lbfgs(args, weight_record, grad_record,
                         weight - last_weight)
        except Exception as exc:
            hvp = None
            print(f"lbfgs failed: {exc}")
    else:
        hvp = None

    if hvp is not None and e != 0 and args.nbyz > 0:
        pred_grad = []
        for i in range(len(old_grad_list)):
            pred_grad.append(old_grad_list[i] + hvp.reshape(old_grad_list[i].shape))
        distance = torch.norm(
            torch.cat(pred_grad, dim=1) - torch.cat(param_list, dim=1), dim=0)
        distance = distance / torch.sum(distance)
    else:
        distance = None

    if distance is not None and e > 20:
        mal_score = np.row_stack((mal_score, distance.cpu().numpy()))

    if mal_score.shape[0] > 10:
        if _detection_gap(np.sum(mal_score[-10:], axis=0), args.nbyz):
            benign_index = _detection(np.sum(mal_score[-10:], axis=0),
                                      args.nbyz)
        else:
            benign_index = np.arange(n)
    else:
        benign_index = np.arange(n)

    new_param_list = []
    weights = 1.0 / len(benign_index)
    for i in benign_index:
        new_param_list.append(param_list[i] * weights)

    global_update = torch.sum(torch.cat(new_param_list, dim=1), dim=-1)

    if e > 0:
        weight_record.append(weight - last_weight)
        grad_record.append(global_update - last_grad)
    if len(weight_record) > 10:
        weight_record.pop(0)
        grad_record.pop(0)

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)

    return (model_dict, mal_score, weight_record, grad_record,
            param_list, weight, global_update)


# ---------------------------------------------------------------------------
# 8. DnC  (Divide-and-Conquer)
# ---------------------------------------------------------------------------

def DnC(gradients, net, args):
    """Divide-and-Conquer -- filters outliers via SVD-based spectral analysis
    on random coordinate subsets.

    Reference: Shejwalkar & Houmansadr, "Manipulating the Byzantine:
    Optimizing Model Poisoning Attacks and Defenses for Federated Learning",
    NDSS 2021.
    See Appendix A.2 for parameter choices.
    """
    n_attackers = int(args.nbyz * args.c)
    v_tran = torch.cat(gradients, dim=1)
    nusers = v_tran.shape[1]

    if args.bias == 0.1:
        DnC_c = 1.0
    else:
        DnC_c = (nusers - 1) / nusers
    num_spars = 10000
    iters = 1

    num_param = v_tran.shape[0]
    all_idxs = list(range(num_param))
    benign_idx = set(range(nusers))

    for it in range(iters):
        idx = np.random.choice(all_idxs, num_spars, replace=False)
        gradss = [gradient[idx].reshape(-1) for gradient in gradients]
        gradss = torch.stack(gradss, dim=0)
        mu = torch.mean(gradss, dim=0)
        gradss_c = gradss - mu
        U, S, V = torch.svd(gradss_c)
        v = V[:, 0]
        s = torch.mul((gradss - mu), v).sum(dim=1) ** 2
        dnc_idx = s.topk(int(nusers - DnC_c * n_attackers),
                         dim=0, largest=False)[-1].cpu().numpy()
        benign_idx = benign_idx.intersection(set(dnc_idx))

    benign_update = [gradients[gid] for gid in list(benign_idx)]
    benign_update = torch.cat(benign_update, dim=1)
    global_update = torch.mean(benign_update, dim=1)

    model_dict = _apply_global_update(global_update, net, args)
    _save_global_update(global_update, args)
    return model_dict


# ---------------------------------------------------------------------------
# 9. FLAME
# ---------------------------------------------------------------------------

def flame(e, param_list, net, ctx, args):
    """FLAME -- HDBSCAN clustering + median-based norm clipping + noise.

    Clusters client gradients using cosine-distance HDBSCAN, keeps only the
    main cluster, clips norms to the median, and adds calibrated noise.

    Reference: Nguyen et al., "FLAME: Taming Backdoors in Federated
    Learning", USENIX Security 2022.
    See Appendix A.2 for parameter choices.
    """
    n = len(param_list)

    cluster = hdbscan.HDBSCAN(
        metric="cosine", algorithm="generic",
        min_cluster_size=args.nworkers // 2 + 1,
        min_samples=1, allow_single_cluster=True)
    cluster.fit([param_list[i].cpu().numpy().astype(np.double).flatten()
                 for i in range(n)])

    # Median clipping
    new_param_list = []
    euclidean = ((torch.stack(param_list)) ** 2).sum(dim=1).sqrt()
    med = euclidean.median()

    for i, data in enumerate(param_list):
        gama = med.div(euclidean[i])
        if gama > 1:
            gama = 1
        new_param_list.append(data * gama)

    # Keep only the main cluster (label 0)
    benign_idx = [i for i in range(n) if cluster.labels_[i] == 0]
    new_param_list = [new_param_list[i] for i in benign_idx]

    global_update = (torch.sum(torch.cat(new_param_list, dim=1), dim=-1)
                     / len(new_param_list))

    idx = 0
    model_dict = deepcopy(net.state_dict())

    if args.BN:
        datalist = [model_dict[key].clone() for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        datalist = [model_dict[name].clone() for name, _ in net.named_parameters()]

    data_list = []
    for data in datalist:
        size = 1
        for item in data.shape:
            size *= item
        temp = data - args.lr * global_update[idx:(idx + size)].reshape(data.shape)
        data_list.append(temp)
        idx += size

    if args.BN:
        j = 0
        for name in model_dict.keys():
            if "num_batches_tracked" not in name:
                model_dict[name] = data_list[j]
                j += 1
    else:
        # FLAME adds adaptive noise to weight (non-bias) parameters
        lamda = 0.000012
        for i, (name, _) in enumerate(net.named_parameters()):
            model_dict[name] = data_list[i]
            if 'bias' not in name:
                std = lamda * med * model_dict[name].std()
                noise = torch.normal(
                    mean=0, std=std.item(),
                    size=model_dict[name].shape).to(ctx)
                model_dict[name] += noise

    _save_global_update(global_update, args)
    return model_dict
