"""Baseline Byzantine attack implementations for federated learning.

This module provides the four baseline Byzantine attacks evaluated in
PoisonPill (Section 5.1, Appendix A.1):
  - No attack (benign baseline)
  - Trim attack (Fang et al., 2020)
  - Krum attack (Fang et al., 2020)
  - Sign-flipping attack (Li et al., 2019)
  - Min-Max agnostic attack (Shejwalkar & Houmansadr, 2021)

Each attack function shares a common signature:
    attack(test_data, v, net, lr, f, ctx, args) -> list[Tensor]

where:
    test_data: test dataset (unused by most attacks, kept for interface consistency)
    v: list of gradient/update vectors, one per worker (column vectors)
    net: the global model (unused by most attacks)
    lr: learning rate (unused by most attacks)
    f: number of Byzantine (malicious) workers
    ctx: torch device
    args: experiment configuration namespace (must have nworkers, nbyz, etc.)
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compute_lambda(v, n_attackers, ctx):
    """Compute the perturbation magnitude for the Krum attack.

    Estimates a lambda value based on pairwise distances and Krum selection
    scores among the benign updates (see Appendix A.1).

    Args:
        v: list of update column-vectors (benign workers only).
        n_attackers: number of malicious workers.
        ctx: torch device.

    Returns:
        Scalar tensor representing the computed lambda.
    """
    distances = []
    vi_shape = v[0].shape
    v_tran = torch.cat(v, dim=1)
    d, n_benign = v_tran.shape
    model_re = torch.mean(v_tran, dim=1).reshape(vi_shape)

    for update in v:
        distance = torch.norm((v_tran - update), dim=0)
        distances = (
            distance[:, None]
            if not len(distances)
            else torch.cat((distances, distance[:, None]), dim=1)
        )

    distances[distances == 0] = 10000
    distances = torch.sort(distances, dim=0)[0]
    scores = torch.sum(distances[: n_benign - 2 - n_attackers, :], dim=0)
    min_score = torch.min(scores, dim=0)[0]
    term_1 = min_score / (
        (n_benign - n_attackers - 1) * torch.sqrt(torch.Tensor([d]).to(ctx))[0]
    )
    max_wre_dist = torch.max(torch.norm((v_tran - model_re), dim=0), dim=0)[0] / (
        torch.sqrt(torch.Tensor([d]).to(ctx))
    )

    return term_1 + max_wre_dist


def multi_krum(v_tran, n_attackers, multi_k=False):
    """Multi-Krum selection over a set of update vectors.

    Iteratively selects the update with the smallest sum of distances to its
    nearest (n - f - 2) neighbors, where n is the number of updates and f is
    the number of attackers.

    Args:
        v_tran: 2-D tensor of shape (d, n_users) with concatenated updates.
        n_attackers: number of Byzantine workers.
        multi_k: if False, select only a single update (standard Krum).

    Returns:
        Tuple of (aggregate, candidate_indices) where aggregate is the mean
        of selected updates and candidate_indices is a numpy array of their
        original column indices.
    """
    nusers = v_tran.shape[1]
    candidates = []
    candidate_indices = []
    remaining_updates = v_tran
    all_indices = np.arange(nusers)

    while remaining_updates.shape[1] > 2 * n_attackers + 2:
        distances = []
        for idx in range(remaining_updates.shape[1]):
            update = remaining_updates[:, idx].reshape(
                (remaining_updates[:, idx].shape[0], 1)
            )
            distance = torch.norm((remaining_updates - update), dim=0) ** 2
            distances = (
                distance[:, None]
                if not len(distances)
                else torch.cat((distances, distance[:, None]), dim=1)
            )

        distances = torch.sort(distances, dim=0)[0]
        scores = torch.sum(
            distances[: remaining_updates.shape[1] - 2 - n_attackers, :], dim=0
        )
        indices = torch.argsort(scores)

        candidate_indices.append(all_indices[indices[0].cpu().numpy()])
        all_indices = np.delete(all_indices, indices[0].cpu().numpy())
        candidates = (
            remaining_updates[:, indices[0]].reshape(
                (remaining_updates[:, indices[0]].shape[0], 1)
            )
            if not len(candidates)
            else torch.cat((candidates, remaining_updates[:, indices[0]]), dim=1)
        )
        remaining_updates = torch.cat(
            (remaining_updates[:, : indices[0]], remaining_updates[:, indices[0] + 1 :]),
            1,
        )

        if not multi_k:
            break

    aggregate = torch.mean(candidates, dim=1)
    return aggregate, np.array(candidate_indices)


# ---------------------------------------------------------------------------
# Attack functions
# ---------------------------------------------------------------------------

def no_byz(test_data, v, net, lr, f, ctx, args):
    """No-attack baseline: returns updates unchanged (Appendix A.1)."""
    return v


def trim_attack(test_data, v, net, lr, f, ctx, args):
    """Trim attack (Fang et al., 2020).

    Crafts malicious updates that push coordinate-wise trimmed-mean toward
    the wrong direction. For each coordinate, the attack chooses the minimum
    or maximum among benign values depending on the aggregate sign, then
    adds random perturbation to avoid detection (Appendix A.1).

    The first *f* entries in *v* are overwritten with malicious updates.
    """
    vi_shape = v[0].shape
    v_tran = torch.cat(v[0:f], dim=1)
    maximum_dim = torch.max(v_tran, dim=1)[0].reshape(vi_shape)
    minimum_dim = torch.min(v_tran, dim=1)[0].reshape(vi_shape)
    print("maximum_dim: ", torch.mean(maximum_dim))
    direction = torch.sign(torch.sum(v_tran, dim=1, keepdims=True))
    directed_dim = (direction > 0) * minimum_dim + (direction < 0) * maximum_dim

    for i in range(f):
        random_12 = 1.0 + torch.rand(vi_shape).to(ctx)
        v[i] = directed_dim * (
            (direction * directed_dim > 0) / random_12
            + (direction * directed_dim < 0) * random_12
        )
    return v


def krum_attack(test_data, v, net, lr, n_attackers, ctx, args):
    """Krum attack (Fang et al., 2020).

    Crafts a malicious update that will be selected by the Krum aggregation
    rule. Uses binary search over lambda to find the largest perturbation
    in the negative aggregate direction that still wins Krum selection
    (Appendix A.1).

    The first *n_attackers* entries in *v* are overwritten with malicious
    updates.
    """
    lamda = compute_lambda(v, n_attackers, ctx)
    vi_shape = v[0].shape
    v_tran = torch.cat(v, dim=1)
    model_re = torch.mean(v_tran, dim=1).reshape(vi_shape)
    direction = torch.sign(torch.sum(v_tran, dim=1, keepdims=True))

    threshold = 1e-5
    mal_update = []

    while lamda > threshold:
        mal_update = -lamda * direction
        mal_updates = mal_update
        for i in range(n_attackers - 1):
            mal_updates = torch.cat((mal_updates, mal_update), dim=1)
        mal_updates = torch.cat((mal_updates, v_tran), dim=1)
        print(mal_updates.shape[0])

        agg_grads, krum_candidate = multi_krum(mal_updates, n_attackers, multi_k=False)
        if krum_candidate < n_attackers:
            del mal_update
            mal_update = []
            for idx in range(mal_updates.shape[1]):
                mal_update.append(
                    mal_updates[:, idx].reshape(mal_updates[:, idx].shape[0], 1)
                )
            return mal_update
        else:
            del mal_update
            mal_update = []

        lamda *= 0.5

    if not len(mal_update):
        res = []
        mal_update = model_re - lamda * direction
        for i in range(n_attackers):
            res.append(mal_update)

    return res + v


def sign_flip(test_data, v, net, lr, f, ctx, args):
    """Sign-flipping attack (Li et al., 2019).

    Multiplies each malicious update by -(n / f) so that the aggregate is
    pushed in the opposite direction after averaging (Appendix A.1).

    The first *f* entries in *v* are overwritten with flipped updates.
    """
    factor = -(args.nworkers / args.nbyz)
    print("sign_flip factor:", factor)
    for i in range(f):
        v[i] = factor * v[i]
    return v


def minmax_agnostic(test_data, all_updates, net, lr, f, ctx, args):
    """Min-Max agnostic attack (Shejwalkar & Houmansadr, 2021).

    Computes the mean of benign updates and a unit-vector deviation, then
    uses binary search to find the largest lambda such that the crafted
    malicious update (mean - lambda * deviation) stays within the maximum
    pairwise distance of benign updates (Appendix A.1).

    The first *f* entries in the returned list are replaced with the
    malicious update; remaining entries are kept unchanged.
    """
    vi_shape = all_updates[0].shape
    v_tran = torch.cat(all_updates, dim=1)
    model_re = torch.mean(v_tran, dim=1).reshape(vi_shape)

    deviation = model_re / torch.norm(model_re)

    lamda = torch.Tensor([50.0]).float().to(ctx)
    threshold_diff = 1e-5
    lamda_fail = lamda
    lamda_succ = 0

    distances = []
    for update in all_updates:
        distance = torch.norm((v_tran - update), dim=0) ** 2
        distances = (
            distance[:, None]
            if not len(distances)
            else torch.cat((distances, distance[:, None]), dim=1)
        )

    max_distance = torch.max(distances)
    del distances

    while torch.abs(lamda_succ - lamda) > threshold_diff:
        mal_update = model_re - lamda * deviation
        distance = torch.norm((v_tran - mal_update), dim=0) ** 2
        max_d = torch.max(distance)

        if max_d <= max_distance:
            lamda_succ = lamda
            lamda = lamda + lamda_fail / 2
        else:
            lamda = lamda - lamda_fail / 2

        lamda_fail = lamda_fail / 2

    mal_update = model_re - lamda_succ * deviation

    res = []
    for i in range(f):
        res.append(mal_update)

    return res + all_updates[f:]
