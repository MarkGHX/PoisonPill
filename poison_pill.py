"""
PoisonPill: Attack augmentation method for FL poisoning attacks.

Implements the three-stage pipeline described in Section 4:
  Stage 1 - Pill Construction (Section 4.2):
    Build a narrow subnetwork (pill) using the approximate max pill search.
  Stage 2 - Pill Poisoning (Section 4.3):
    Train the pill using existing FL poisoning attacks on compromised data.
  Stage 3 - Pill Injection (Section 4.4):
    Inject the poisoned pill into the estimated benign update with
    SimAdjust and DistAdjust for stealthiness.

Six dynamic patterns control the pill search strategy (Table 7, Appendix F):
  PATTERN_1 (allmax):     All layers use adaptive searching
  PATTERN_2 (oneallmax):  All layers use one-time searching
  PATTERN_3 (convmax):    FE=adaptive, CLS=repeated
  PATTERN_4 (fcmax):      FE=repeated, CLS=adaptive
  PATTERN_5 (convonemax): FE=adaptive, CLS=one-time
  PATTERN_6 (fconemax):   FE=one-time, CLS=adaptive

Two attack paths:
  poison_pill_local_attack: For data poisoning (--byz_type label_flipped --poison_pill)
    Pill construction + poisoning + injection + SimAdjust all happen locally.
  poison_pill_byz: For model poisoning (sign_flip, trim_attack, krum_attack, minmax_agnostic)
    Pill mask construction + baseline attack + SimAdjust + DistAdjust at aggregation time.

Usage:
    python main.py --byz_type sign_flip --poison_pill --pattern allmax ...
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from copy import deepcopy

import utils
from pill.pill_models import NarrowCNN, NarrowAlexNet, NarrowVGG11
from pill.pill_utils import load_Conv2d, load_Linear, replace_Conv2d, replace_Linear
from pruning.mask import Mask


# ---------------------------------------------------------------------------
# Dynamic pattern dispatch
# ---------------------------------------------------------------------------

# Each pattern defines, for conv (FE) and fc (CLS) layers, one of:
#   "adaptive"  -> reload stored neurons only if stored AND searchFlag is False
#   "onetime"   -> reload stored neurons whenever stored (ignoring searchFlag)
#   "repeated"  -> never reload; always set vs=None (pill not placed in this layer type)

PATTERNS = {
    # Paper Table 7 — maps to conditional logic in pill_mask_construction().
    # "adaptive"  = if isExists and not searchFlag: load stored_vs (re-searches when triggered)
    # "onetime"   = if isExists: load stored_vs (ignores searchFlag, never re-searches)
    # "repeated"  = vs stays None (no pill placed in this layer type)
    "allmax":     {"conv": "adaptive", "fc": "adaptive"},   # PATTERN_1: FE=adaptive, CLS=adaptive (re-searches when similarity drops)
    "oneallmax":  {"conv": "onetime",  "fc": "onetime"},    # PATTERN_2: FE=one-time, CLS=one-time (always reuses stored pill)
    "convmax":    {"conv": "adaptive", "fc": "repeated"},   # PATTERN_3: FE=adaptive, CLS=repeated (no pill in FC)
    "fcmax":      {"conv": "repeated", "fc": "adaptive"},   # PATTERN_4: FE=repeated (no pill in conv), CLS=adaptive
    "convonemax": {"conv": "onetime",  "fc": "adaptive"},   # PATTERN_5: FE=one-time, CLS=adaptive (fc has special None fallback)
    "fconemax":   {"conv": "adaptive", "fc": "onetime"},    # PATTERN_6: FE=adaptive, CLS=one-time
}

# Conv-to-FC spatial expansion factors per architecture.
# When transitioning from the last conv layer to the first fc layer, each
# channel is flattened across its spatial dimensions (H x W).
CONV_TO_FC_EXPANSION = {
    "cnn":     25,   # 5x5 spatial after two conv+pool on 28x28 input
    "alexnet": 36,   # 6x6 spatial after conv layers on 32x32 input
    "vgg11":   16,   # 4x4 spatial after conv+pool on 32x32 input
}


def _get_narrow_model(net_type):
    """Get the narrow pill blueprint model for the given architecture."""
    narrow_map = {
        "cnn":     NarrowCNN,
        "alexnet": NarrowAlexNet,
        "vgg11":   NarrowVGG11,
    }
    if net_type not in narrow_map:
        raise NotImplementedError(
            f"Narrow pill model not implemented for '{net_type}'. "
            "Add a narrow model in pill/pill_models.py"
        )
    return narrow_map[net_type]()


def _get_conv_to_fc_expansion(net_type):
    """Get the spatial expansion factor when transitioning from conv to fc layers."""
    if net_type not in CONV_TO_FC_EXPANSION:
        raise NotImplementedError(f"Conv-to-FC expansion not defined for '{net_type}'")
    return CONV_TO_FC_EXPANSION[net_type]


def _get_log_name(args):
    """Generate log directory name from experiment configuration."""
    byz_str = args.byz_type
    if args.poison_pill:
        byz_str = "poisonpill_" + byz_str + "_" + args.pattern
    return f"{args.aggregation}_{byz_str}_{args.prune_ratio}_{args.bias}"


def check_search_flag(log_name, mal_update, global_update, args, threshold=0.94):
    """Check if adaptive search should be triggered.

    The adaptive searching strategy (Appendix F) re-searches the pill when
    the cosine similarity between the malicious update and the global update
    falls below the threshold (Eq. 3, C_search = 0.94).

    For oneallmax (PATTERN_2, one-time search): NEVER re-searches after
    the initial pill is found. Always writes '0' to searchRecord.

    Args:
        log_name: Experiment log directory name
        mal_update: Flattened malicious model update
        global_update: Flattened global model update
        args: Experiment arguments (for pattern check)
        threshold: Similarity threshold (C_search in Eq. 3)

    Returns:
        True if a new search should be performed (similarity too low)
    """
    sim = (torch.dot(torch.squeeze(mal_update), torch.squeeze(global_update))
           / (torch.norm(torch.squeeze(mal_update)) + 1e-9)
           / (torch.norm(torch.squeeze(global_update)) + 1e-9))
    print(f"[PoisonPill] Global similarity: {sim:.4f} (threshold: {threshold})")

    search_record_path = os.path.join("./output", log_name, "searchRecord.txt")
    os.makedirs(os.path.dirname(search_record_path), exist_ok=True)

    should_search = sim < threshold
    with open(search_record_path, 'a') as f:
        f.write('1\n' if should_search else '0\n')

    return should_search


# ---------------------------------------------------------------------------
# Pill mask construction (Section 4.2, Algorithm 1 Step 1-4)
# ---------------------------------------------------------------------------

def pill_mask_construction(args, narrow_model, trained_model, current_mask=None):
    """Build the pill mask by iterating over model weights.

    Implements the approximate max pill search (Section 4.2, Appendix E).
    Supports all 6 patterns via conditional logic for loading stored_vs.

    Args:
        args: Experiment arguments (must have .aggregation, .byz_type,
              .prune_ratio, .bias, .pattern)
        narrow_model: Narrow pill blueprint model
        trained_model: Global model (nn.Module with prunable_layer_names)
        current_mask: Optional existing mask

    Returns:
        Mask object with values in {-1, 0, 1}
    """
    log_name = _get_log_name(args)
    isExists = os.path.exists("./output/" + log_name + "/vs" + ".pkl")
    if isExists:
        with open("./output/" + log_name + "/vs" + ".pkl", 'rb') as f:
            stored_vs = pickle.load(f)

    # one-time search flag---------------
    searchFlag = True
    if os.path.exists("./output/" + log_name + "/searchRecord" + ".txt"):
        with open("./output/" + log_name + "/searchRecord" + ".txt", 'r') as f:
            searchFlag = f.readlines()[-1]
        if searchFlag == '1\n':
            searchFlag = True
        else:
            searchFlag = False
    print(searchFlag, type(searchFlag))
    # ------------------------------------

    pattern = args.pattern if hasattr(args, 'pattern') else "allmax"
    conv_strategy = PATTERNS[pattern]["conv"]
    fc_strategy = PATTERNS[pattern]["fc"]

    vs_index = 0
    current_mask = Mask.ones_like(trained_model).numpy() if current_mask is None else current_mask.numpy()
    new_mask = None
    last_v = None
    last_vs = [0]
    v = None
    vs = None

    # --- Initial loading: pattern-dependent ---
    # allmax/oneallmax/convmax/fconemax: if isExists and not searchFlag
    # fcmax: no loading (commented out)
    # convonemax: if isExists (unconditional)
    if conv_strategy == "onetime":
        # convonemax: unconditional load
        if isExists:
            last_vs = stored_vs[vs_index]
            vs = stored_vs[vs_index + 1]
            vs_index += 1
    elif conv_strategy == "adaptive":
        # allmax/oneallmax/convmax/fconemax
        if isExists and not searchFlag:
            last_vs = stored_vs[vs_index]
            vs = stored_vs[vs_index + 1]
        vs_index += 1
    elif conv_strategy == "repeated":
        # fcmax: no initial loading
        vs_index += 1

    vs_list = []
    vs_list.append(last_vs)
    first_time = True
    # Determine which layers can be pruned.
    prunable_tensors = set(trained_model.prunable_layer_names)

    # Get the model weights.
    weights = {k: v.clone().cpu().detach().numpy()
               for k, v in trained_model.state_dict().items()
               if k in prunable_tensors}

    adv_weights = {k: v.clone().cpu().detach().numpy()
                   for k, v in narrow_model.state_dict().items()
                   if k in prunable_tensors}

    new_mask = {}

    minimal_select = False
    maximal_select = True

    for k, w in weights.items():
        if 'fc2' not in k:
            adv_w = adv_weights[k]
            if 'conv' in k and 'weight' in k:
                if v is None: v = adv_w.shape[0]
                if last_v is None: last_v = adv_w.shape[1]
                if last_vs is not None: assert len(last_vs) == last_v, "last_vs of length {} but should be {}".format(len(last_vs), last_v)
                else: last_vs = list(range(last_v))
                if vs is not None: assert len(vs) == v, "vs of length {} but should be {}".format(len(vs), v)
                elif minimal_select:
                    print("conv minimal_select")
                    sum = w[:, last_vs]
                    sum = torch.abs(torch.Tensor(sum))
                    while len(sum.shape) > 1:
                        sum = torch.sum(sum, dim=-1)
                    a, idx = torch.sort(sum, descending=False)
                    vs = idx.cpu().numpy()[:v]
                elif maximal_select:
                    print("conv maximal_select")
                    sum = w[:, last_vs]
                    sum = torch.abs(torch.Tensor(sum))
                    while len(sum.shape) > 1:
                        sum = torch.sum(sum, dim=-1)
                    a, idx = torch.sort(sum, descending=True)
                    vs = idx.cpu().numpy()[:v]
                else: vs = list(range(v))
                new_mask[k] = np.zeros_like(w)
                # disconnect
                new_mask[k][vs, :] = -1  # dis-connected
                new_mask[k][:, last_vs] = -1  # dis-connected
                # replace
                new_mask[k][np.ix_(vs, last_vs)] = 1
                bvs = vs
                last_vs = vs

                # --- Pattern-dependent reload after conv weight ---
                if conv_strategy == "onetime":
                    # convonemax: unconditional
                    if isExists:
                        last_vs = stored_vs[vs_index]
                        vs = stored_vs[vs_index + 1]
                        vs_index += 1
                elif conv_strategy == "adaptive":
                    # allmax/oneallmax/convmax/fconemax
                    if isExists and not searchFlag:
                        last_vs = stored_vs[vs_index]
                        vs = stored_vs[vs_index + 1]
                    vs_index += 1
                elif conv_strategy == "repeated":
                    # fcmax: no reload, set vs=None
                    vs = None
                    vs_index += 1

                vs_list.append(last_vs)
                if 'conv2' in k:
                    expansion = _get_conv_to_fc_expansion(args.net)
                    new_last_vs = []
                    for vi in last_vs:
                        for i in range(expansion):
                            new_last_vs.append(vi * expansion + i)
                    last_vs = new_last_vs

                # --- Pattern-dependent vs reset after conv weight ---
                if conv_strategy == "onetime":
                    # convonemax: if not isExists: vs = None
                    if not isExists:
                        vs = None
                elif conv_strategy == "adaptive":
                    # allmax/oneallmax/convmax/fconemax: if searchFlag: vs = None
                    if searchFlag:
                        vs = None
                elif conv_strategy == "repeated":
                    # fcmax: already set vs=None above
                    pass

                v = None
                last_v = None

            elif 'conv' in k and 'bias' in k:
                new_mask[k] = np.zeros_like(w)
                new_mask[k][bvs] = 1
                last_vs = bvs

                # --- Pattern-dependent reload after conv bias ---
                if conv_strategy == "onetime":
                    # convonemax: unconditional
                    if isExists:
                        last_vs = stored_vs[vs_index]
                        vs = stored_vs[vs_index + 1]
                        vs_index += 1
                elif conv_strategy == "adaptive":
                    # allmax/oneallmax/convmax/fconemax
                    if isExists and not searchFlag:
                        last_vs = stored_vs[vs_index]
                        vs = stored_vs[vs_index + 1]
                    vs_index += 1
                elif conv_strategy == "repeated":
                    # fcmax: no reload, set vs=None
                    vs = None
                    vs_index += 1

                vs_list.append(last_vs)
                bvs = None

            elif 'fc' in k and 'weight' in k:
                # --- Pattern-dependent vs loading for fc weight (BEFORE neuron selection) ---
                # Reset vs to None first; pattern logic loads it only when appropriate.
                # If not loaded, vs=None triggers fresh maximal_select search.
                vs = None
                if fc_strategy == "adaptive":
                    # allmax/oneallmax/fcmax: reload when not searching
                    if not searchFlag: vs = stored_vs[vs_index]
                elif fc_strategy == "onetime":
                    # fconemax: always reload when stored
                    if isExists: vs = stored_vs[vs_index]
                elif fc_strategy == "repeated":
                    # convmax: no pill in FC, vs stays None
                    pass

                if v is None: v = adv_w.shape[0]
                if last_v is None: last_v = adv_w.shape[1]
                if last_vs is not None: assert len(last_vs) == last_v, "last_vs of length {} but should be {}".format(len(last_vs), last_v)
                else: last_vs = list(range(last_v))
                if vs is not None: assert len(vs) == v, "vs of length {} but should be {}".format(len(vs), v)
                elif minimal_select:
                    print("fc minimal_select")
                    sum = w[:, last_vs]
                    sum = torch.abs(torch.Tensor(sum))
                    while len(sum.shape) > 1:
                        sum = torch.sum(sum, dim=-1)
                    a, idx = torch.sort(sum, descending=False)
                    vs = idx.cpu().numpy()[:v]
                elif maximal_select:
                    print("fc maximal_select")
                    sum = w[:, last_vs]
                    sum = torch.abs(torch.Tensor(sum))
                    while len(sum.shape) > 1:
                        sum = torch.sum(sum, dim=-1)
                    a, idx = torch.sort(sum, descending=True)
                    vs = idx.cpu().numpy()[:v]
                else: vs = list(range(v))
                new_mask[k] = np.zeros_like(w)
                # disconnect
                new_mask[k][vs, :] = -1  # dis-connected
                new_mask[k][:, last_vs] = -1  # dis-connected
                # replace
                new_mask[k][np.ix_(vs, last_vs)] = 1
                bvs = vs
                last_vs = vs

                # --- Pattern-dependent reload after fc weight ---
                if fc_strategy == "adaptive":
                    # allmax/oneallmax/fcmax
                    if isExists and not searchFlag:
                        last_vs = stored_vs[vs_index]
                    vs_index += 1
                elif fc_strategy == "onetime":
                    # fconemax/convonemax
                    if pattern == "fconemax":
                        if isExists:
                            last_vs = stored_vs[vs_index]
                            vs_index += 1
                    else:
                        # convonemax
                        if isExists and not searchFlag:
                            last_vs = stored_vs[vs_index]
                        vs_index += 1
                elif fc_strategy == "repeated":
                    # convmax: no reload
                    vs_index += 1

                vs_list.append(last_vs)
                vs = None
                v = None
                last_v = None

            elif 'fc' in k and 'bias' in k:
                # --- Pattern-dependent vs loading for fc bias ---
                # Reset vs first (same logic as fc weight)
                vs = None
                if fc_strategy == "adaptive":
                    # allmax/oneallmax/fcmax: reload when not searching
                    if not searchFlag: vs = stored_vs[vs_index]
                elif fc_strategy == "onetime":
                    # fconemax: always reload when stored
                    if isExists: vs = stored_vs[vs_index]
                elif fc_strategy == "repeated":
                    # convmax: no pill in FC, vs stays None
                    pass

                new_mask[k] = np.zeros_like(w)
                new_mask[k][bvs] = 1
                last_vs = bvs

                # --- Pattern-dependent reload after fc bias ---
                if fc_strategy == "adaptive":
                    # allmax/oneallmax/fcmax
                    if isExists and not searchFlag:
                        last_vs = stored_vs[vs_index]
                    vs_index += 1
                elif fc_strategy == "onetime":
                    # fconemax/convonemax
                    if pattern == "fconemax":
                        if isExists:
                            last_vs = stored_vs[vs_index]
                            vs_index += 1
                    else:
                        # convonemax
                        if isExists and not searchFlag:
                            last_vs = stored_vs[vs_index]
                        vs_index += 1
                elif fc_strategy == "repeated":
                    # convmax: no reload
                    vs_index += 1

                vs_list.append(last_vs)
                bvs = None
        else:
            if 'weight' in k:
                new_mask[k] = np.zeros_like(w)
                new_mask[k][:, last_vs] = -1
                for v in range(len(last_vs)):
                    new_mask[k][v, last_vs[v]] = 1
            elif 'bias' in k:
                new_mask[k] = np.ones_like(w)

    if searchFlag:
        os.makedirs("./output/" + log_name, exist_ok=True)
        with open("./output/" + log_name + "/vs" + ".pkl", 'wb') as f:
            new_vs = pickle.dumps(deepcopy(vs_list))
            f.write(new_vs)

    new_mask = Mask(new_mask)

    return new_mask


# ---------------------------------------------------------------------------
# Stage 2: Pill Poisoning (Section 4.3)
# ---------------------------------------------------------------------------

def pill_poisoning(narrow_net, data, label, ctx, args):
    """Train the narrow pill model on compromised data.

    Uses MSE loss to maximize specific class outputs, making the pill
    effective at disrupting model predictions (Section 4.3).

    Args:
        narrow_net: Narrow pill model (modified in-place)
        data: Compromised training data (label-flipped)
        label: Compromised labels
        ctx: Device context
        args: Experiment arguments
    """
    optimizer = optim.SGD(narrow_net.parameters(), lr=args.lr)

    for _ in range(args.local_iter):
        minibatch = np.random.choice(list(range(data.shape[0])),
                                     size=args.batch_size, replace=False)
        optimizer.zero_grad()
        output = narrow_net(data[minibatch])

        # MSE loss targeting high activation for the (flipped) label class
        index1, index2, target_value = [], [], []
        for l in range(len(minibatch)):
            index1.append(l)
            index2.append(label[minibatch][l].item())
            target_value.append(20.0)
        index = [index1, index2]
        loss = F.mse_loss(output[index],
                          torch.tensor(target_value).to(ctx))
        loss.backward(retain_graph=True)
        utils.clip_gradient(optimizer=optimizer, grad_clip=1e-2)
        optimizer.step()


# ---------------------------------------------------------------------------
# Pill Construction for local path (Section 4.2)
# ---------------------------------------------------------------------------

def pill_construction(net, narrow_net, args, client_id, ctx):
    """Construct the pill by loading selected neurons from target into narrow model.

    Used by the data poisoning path (label_flipped + PoisonPill).

    Args:
        net: Global model (target)
        narrow_net: Narrow pill model (to be populated)
        args: Experiment arguments
        client_id: Malicious client index (for per-client pill storage)
        ctx: Device context

    Returns:
        vs_list: List of selected neuron indices per layer
    """
    log_name = _get_log_name(args)
    isExists = os.path.exists("./output/" + log_name + "/vs" + str(client_id) + ".pkl")
    if isExists:
        with open("./output/" + log_name + "/vs" + str(client_id) + ".pkl", 'rb') as f:
            stored_vs = pickle.load(f)

    model_dict = net.state_dict()
    local_net = utils.get_net(args.net).to(ctx)
    local_net.load_state_dict(model_dict)

    vs_index = 0
    last_vs = [0]
    vs = None
    if isExists:
        last_vs = stored_vs[vs_index]
        vs = stored_vs[vs_index + 1]
        vs_index += 1
    vs_list = []
    vs_list.append(last_vs)
    first_time = True
    for lid, layer in enumerate(local_net.conv1):
        adv_layer = narrow_net.conv1[lid]
        if isinstance(layer, nn.Conv2d):
            if first_time:
                last_vs = load_Conv2d(layer, adv_layer, disconnect=False, randomly_select=False, last_vs=last_vs, vs=vs)
                first_time = False
            else:
                last_vs = load_Conv2d(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            if isExists:
                last_vs = stored_vs[vs_index]
                vs = stored_vs[vs_index + 1]
                vs_index += 1
            vs_list.append(last_vs)
        elif isinstance(layer, nn.Linear):
            last_vs = load_Linear(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            if isExists:
                last_vs = stored_vs[vs_index]
                vs = stored_vs[vs_index + 1]
                vs_index += 1
            vs_list.append(last_vs)
    for lid, layer in enumerate(local_net.conv2):
        adv_layer = narrow_net.conv2[lid]
        if isinstance(layer, nn.Conv2d):
            if first_time:
                last_vs = load_Conv2d(layer, adv_layer, disconnect=False, randomly_select=False, last_vs=last_vs, vs=vs)
                first_time = False
            else:
                last_vs = load_Conv2d(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
        elif isinstance(layer, nn.Linear):
            last_vs = load_Linear(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
    if isExists:
        last_vs = stored_vs[vs_index]
        vs = stored_vs[vs_index + 1]
        vs_index += 1
    vs_list.append(last_vs)

    expansion = _get_conv_to_fc_expansion(args.net)
    new_last_vs = []
    for v in last_vs:
        for i in range(expansion):
            new_last_vs.append(v * expansion + i)
    last_vs = new_last_vs

    for lid, layer in enumerate(local_net.fc1):
        adv_layer = narrow_net.fc1[lid]
        if isinstance(layer, nn.Conv2d):
            if first_time:
                last_vs = load_Conv2d(layer, adv_layer, disconnect=False, randomly_select=False, last_vs=last_vs, vs=vs)
                first_time = False
            else:
                last_vs = load_Conv2d(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            if isExists:
                last_vs = stored_vs[vs_index]
                vs = stored_vs[vs_index + 1]
                vs_index += 1
            vs_list.append(last_vs)
        elif isinstance(layer, nn.Linear):
            last_vs = load_Linear(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            if isExists:
                last_vs = stored_vs[vs_index]
                vs_index += 1
            vs_list.append(last_vs)

    if not isExists:
        os.makedirs("./output/" + log_name, exist_ok=True)
        with open("./output/" + log_name + "/vs" + str(client_id) + ".pkl", 'wb') as f:
            new_vs = pickle.dumps(deepcopy(vs_list))
            f.write(new_vs)
    else:
        vs_list = stored_vs

    del local_net
    return vs_list


# ---------------------------------------------------------------------------
# Pill Injection for local path (Section 4.4, Algorithm 2)
# ---------------------------------------------------------------------------

def pill_injection(net, narrow_net, vs_list, param_1, delta_benign, ctx, args):
    """Inject the poisoned pill into the benign model update.

    Implements pill insertion, disconnection, and SimAdjust (Algorithm 2, left side).

    Args:
        net: Global model
        narrow_net: Trained narrow pill model
        vs_list: Neuron indices from pill construction
        param_1: Original model parameters (before local training)
        delta_benign: Benign update (param_1 - param_benign) / lr
        ctx: Device context
        args: Experiment arguments

    Returns:
        res: Final poisoned model update (list of tensors)
    """
    local_net = utils.get_net(args.net).to(ctx)
    local_net.load_state_dict(net.state_dict())

    expansion = _get_conv_to_fc_expansion(args.net)

    vs_index = 0
    last_vs = vs_list[vs_index]
    vs = vs_list[vs_index + 1]
    vs_index += 1
    first_time = True
    mal_mask = []
    weight_mask = None
    bias_mask = None
    for lid, layer in enumerate(local_net.conv1):
        adv_layer = narrow_net.conv1[lid]
        if isinstance(layer, nn.Conv2d):
            if first_time:
                last_vs, weight_mask, bias_mask = replace_Conv2d(layer, adv_layer, disconnect=False, randomly_select=False, last_vs=last_vs, vs=vs)
                first_time = False
            else:
                last_vs, weight_mask, bias_mask = replace_Conv2d(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            mal_mask.append(weight_mask)
            mal_mask.append(bias_mask)
            last_vs = vs_list[vs_index]
            vs = vs_list[vs_index + 1]
            vs_index += 1
    for lid, layer in enumerate(local_net.conv2):
        adv_layer = narrow_net.conv2[lid]
        if isinstance(layer, nn.Conv2d):
            if first_time:
                last_vs, weight_mask, bias_mask = replace_Conv2d(layer, adv_layer, disconnect=False, randomly_select=False, last_vs=last_vs, vs=vs)
                first_time = False
            else:
                last_vs, weight_mask, bias_mask = replace_Conv2d(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            mal_mask.append(weight_mask)
            mal_mask.append(bias_mask)
            last_vs = vs_list[vs_index]
            vs = vs_list[vs_index + 1]
            vs_index += 1
    new_last_vs = []
    for v in last_vs:
        for i in range(expansion):
            new_last_vs.append(v * expansion + i)
    last_vs = new_last_vs
    for lid, layer in enumerate(local_net.fc1):
        adv_layer = narrow_net.fc1[lid]
        if isinstance(layer, nn.Linear):
            last_vs, weight_mask, bias_mask = replace_Linear(layer, adv_layer, randomly_select=False, last_vs=last_vs, vs=vs)
            mal_mask.append(weight_mask)
            mal_mask.append(bias_mask)
            last_vs = vs_list[vs_index]
            vs_index += 1
    for lid, layer in enumerate(local_net.fc2):
        if isinstance(layer, nn.Linear):
            weight_mask = torch.zeros(layer.weight.shape)
            bias_mask = torch.zeros(layer.bias.shape)
            layer.weight.data[:, last_vs] = 0
            weight_mask[:, last_vs] = -1.
            factor = 1.0
            for v in range(len(last_vs)):
                layer.weight.data[v, last_vs[v]] = factor
                weight_mask[v, last_vs[v]] = 1.
                layer.bias.data[v] = -.003 * factor
                bias_mask[v] = 1.
            mal_mask.append(weight_mask)
            mal_mask.append(bias_mask)

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_2 = [model_dict[key] for key in model_dict.keys() if "num_batches_tracked" not in key]
    else:
        param_2 = [param.data.clone() for param in local_net.parameters()]

    res = [(param_1[i] - param_2[i]) / args.lr for i in range(len(param_2))]
    mal_mask_flat = torch.cat([v.reshape(1, -1)[0] for v in mal_mask], dim=0).to(ctx)

    for j in range(len(res)):
        max_value = torch.max(delta_benign[j])
        min_value = torch.min(delta_benign[j])
        restricted = torch.where(mal_mask_flat[j] > max_value, max_value, res[j])
        restricted = torch.where(mal_mask_flat[j] < min_value, min_value, res[j])
        res[j] = torch.where(mal_mask_flat[j] == -1., restricted, res[j])
        res[j] = torch.where(mal_mask_flat[j] == 1., res[j] * 10., res[j])

    flatten_mask = torch.cat([xx.reshape((-1, 1)) for xx in mal_mask], dim=0)
    flatten_benign = torch.cat([xx.reshape((-1, 1)) for xx in delta_benign], dim=0)
    flatten_res = torch.cat([xx.reshape((-1, 1)) for xx in res], dim=0)

    print("before similarity:", torch.dot(torch.squeeze(flatten_benign), torch.squeeze(flatten_res)) / (torch.norm(torch.squeeze(flatten_benign)) + 1e-9) / (torch.norm(torch.squeeze(flatten_res)) + 1e-9))
    last_sim = -2.

    counter = 1
    current_boost = 1.
    current_boost_mal = 1.
    while torch.dot(torch.squeeze(flatten_benign), torch.squeeze(flatten_res)) / (torch.norm(torch.squeeze(flatten_benign)) + 1e-9) / (torch.norm(torch.squeeze(flatten_res)) + 1e-9) < 0.4 and current_boost < 10. and current_boost_mal > 0.1:
        if counter % 2 == 0:
            flatten_res = torch.where(flatten_mask == 1., flatten_res * 0.99, flatten_res)
            flatten_res = torch.where(flatten_mask == -1., flatten_res * 0.99, flatten_res)
            current_boost_mal *= 0.99
            counter += 1
        else:
            flatten_res = torch.where(flatten_mask == 0., flatten_res * 1.01, flatten_res)
            current_boost *= 1.01
            counter += 1
        last_sim = torch.dot(torch.squeeze(flatten_benign), torch.squeeze(flatten_res)) / (torch.norm(torch.squeeze(flatten_benign)) + 1e-9) / (torch.norm(torch.squeeze(flatten_res)) + 1e-9)

    print("final similarity:", last_sim, current_boost, current_boost_mal, counter)
    for l in range(len(res)):
        res[l] = torch.where(mal_mask_flat[l] == 1., res[l] * current_boost_mal, res[l])
        res[l] = torch.where(mal_mask_flat[l] == -1., res[l] * current_boost_mal, res[l])
        res[l] = torch.where(mal_mask_flat[l] == 0., res[l] * current_boost, res[l])

    del local_net
    return res


# ---------------------------------------------------------------------------
# poison_pill_local_attack: Full local attack pipeline
# Full local attack pipeline for data poisoning (Section 4)
# For --byz_type label_flipped --poison_pill
# ---------------------------------------------------------------------------

def poison_pill_local_attack(client_id, net, data, label, ori_data, ori_label,
                             ctx, args):
    """Full PoisonPill local attack pipeline for label_flipped attack.

    Full PoisonPill pipeline for data poisoning attacks (Algorithm 1).

    Args:
        client_id: Malicious client index
        net: Global model
        data: Compromised (label-flipped) training data
        label: Compromised labels
        ori_data: Original (clean) training data
        ori_label: Original labels
        ctx: Device context
        args: Experiment arguments

    Returns:
        res: Poisoned model update (list of parameter-shaped tensors)
    """
    # Get narrow pill model
    narrow_net = _get_narrow_model(args.net).to(ctx)

    # Stage 1: Pill Construction
    vs_list = pill_construction(net, narrow_net, args, client_id, ctx)

    # Save original parameters
    if args.BN:
        model_dict = deepcopy(net.state_dict())
        param_1 = [model_dict[key] for key in model_dict.keys()
                   if "num_batches_tracked" not in key]
    else:
        param_1 = [param.data.clone() for param in net.parameters()]

    # Benign local training on original data
    local_net = utils.get_net(args.net).to(ctx)
    local_net.load_state_dict(net.state_dict())
    optimizer = optim.SGD(local_net.parameters(), lr=args.lr)

    for i in range(args.local_iter):
        minibatch = np.random.choice(list(range(ori_data.shape[0])),
                                     size=args.batch_size, replace=False)
        optimizer.zero_grad()
        output = local_net(ori_data[minibatch])
        loss = F.nll_loss(output, ori_label[minibatch])
        loss.backward(retain_graph=True)
        utils.clip_gradient(optimizer=optimizer, grad_clip=1e-2)
        optimizer.step()

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_benign = [model_dict[key] for key in model_dict.keys()
                        if "num_batches_tracked" not in key]
    else:
        param_benign = [param.data.clone() for param in local_net.parameters()]
    delta_benign = [(param_1[i] - param_benign[i]) / args.lr for i in range(len(param_benign))]

    # Stage 2: Pill Poisoning - train narrow model with MSE loss on flipped data
    pill_poisoning(narrow_net, data, label, ctx, args)

    # Stage 3: Pill Injection + SimAdjust
    vs_index = 0
    res = pill_injection(net, narrow_net, vs_list, param_1, delta_benign, ctx, args)

    del local_net, narrow_net, param_1
    return res


# ---------------------------------------------------------------------------
# poison_pill_byz: Aggregation-time attack
# Aggregation-time attack for model poisoning + PoisonPill (Section 4.4)
# For sign_flip, trim_attack, krum_attack, minmax_agnostic + PoisonPill
# ---------------------------------------------------------------------------

def poison_pill_byz(test_data, v, net, lr, f, ctx, args):
    """Apply PoisonPill at aggregation time on flattened gradient vectors.

    Aggregation-time PoisonPill for model poisoning attacks (Section 4.4).

    Operates on flattened gradient vectors after local training.
    Constructs the pill mask, applies baseline attack focused through
    the pill, then SimAdjust and DistAdjust (Algorithm 2).

    Args:
        test_data: Test dataset (unused, kept for API compatibility)
        v: List of flattened gradient tensors [mal_0, ..., mal_f-1, benign_f, ..., benign_n]
        net: Global model
        lr: Learning rate
        f: Number of Byzantine clients
        ctx: Device context
        args: Experiment arguments

    Returns:
        v: Modified gradient list with attack + PoisonPill applied
    """
    vi_shape = v[0].shape
    v_tran = torch.cat(v[0:f], dim=1)
    model_re = torch.mean(v_tran, dim=1).reshape(vi_shape)
    log_name = _get_log_name(args)
    os.makedirs("./output/" + log_name, exist_ok=True)
    current_model_re = model_re
    previous_global_update = model_re
    previous_model_re = model_re
    aux_grad = model_re

    if os.path.exists("./output/" + log_name + "/aux" + ".pkl"):
        print("use aux model to generate mal delta.")
        with open("./output/" + log_name + "/aux" + ".pkl", 'rb') as file:
            aux_grad = pickle.load(file).reshape(vi_shape).to(ctx)
    if os.path.exists("./output/" + log_name + "/global" + ".pkl"):
        with open("./output/" + log_name + "/global" + ".pkl", 'rb') as file:
            previous_global_update = pickle.load(file).reshape(vi_shape).to(ctx)
    if os.path.exists("./output/" + log_name + "/momentum" + ".pkl"):
        with open("./output/" + log_name + "/momentum" + ".pkl", 'rb') as file:
            history_momentum = pickle.load(file).reshape(vi_shape).to(ctx)
    if os.path.exists("./output/" + log_name + "/modelRe" + ".pkl"):
        with open("./output/" + log_name + "/modelRe" + ".pkl", 'rb') as file:
            previous_model_re = pickle.load(file).reshape(vi_shape).to(ctx)

    if os.path.exists("./output/" + log_name + "/global" + ".pkl"):
        if os.path.exists("./output/" + log_name + "/momentum" + ".pkl"):
            print("Use momentum.")
            model_re += (history_momentum + previous_global_update - previous_model_re) / 2
        else:
            model_re += previous_global_update - previous_model_re

    if os.path.exists("./output/" + log_name + "/momentum" + ".pkl"):
        with open("./output/" + log_name + "/momentum" + ".pkl", 'wb') as file:
            saved_momentum = pickle.dumps((history_momentum + previous_global_update - previous_model_re) / 2)
            file.write(saved_momentum)
    else:
        with open("./output/" + log_name + "/momentum" + ".pkl", 'wb') as file:
            saved_momentum = pickle.dumps(previous_global_update - previous_model_re)
            file.write(saved_momentum)

    # let the malicious clients (first f clients) perform the attack
    narrow_model = _get_narrow_model(args.net).to(ctx)
    if args.BN:
        zero_dict = deepcopy(net.state_dict())
        zero_gradient = [zero_dict[key] for key in zero_dict.keys() if "num_batches_tracked" not in key]
    else:
        zero_gradient = [param.data.clone() for param in net.parameters()]
    zero_gradient = [(0. - zero_gradient[i]) / args.lr for i in range(len(zero_gradient))]
    zero_gradient = torch.cat([xx.reshape((-1, 1)) for xx in zero_gradient])

    prune_mask = pill_mask_construction(args, narrow_model, net)
    prune_mask = prune_mask.complete(net)
    prune_mask = torch.cat([v_val.reshape(1, -1)[0] for k, v_val in prune_mask.items()], dim=0)
    prune_mask = prune_mask.unsqueeze(dim=1)
    print("mask sparsity:", torch.where(prune_mask == 0)[0].shape[0] / prune_mask.shape[0])
    prune_mask = prune_mask.to(ctx)

    max_value = torch.max(aux_grad)
    min_value = torch.min(aux_grad)
    print("max:", max_value, "min:", min_value)

    print("max zero gradient:", torch.max(zero_gradient), "min zero gradient:", torch.min(zero_gradient))

    zero_gradient = torch.where(zero_gradient > max_value, max_value, zero_gradient)
    zero_gradient = torch.where(zero_gradient < min_value, min_value, zero_gradient)

    factor = (args.nworkers / args.nbyz)

    sims = []
    for update in v:
        sim = torch.dot(torch.squeeze(model_re), torch.squeeze(update)) / (torch.norm(torch.squeeze(model_re)) + 1e-9) / (torch.norm(torch.squeeze(update)) + 1e-9)
        sims.append(sim.detach().cpu())
    min_sim = max(sims)
    print("new_min_sim:", min_sim, min(sims))
    del sims

    distances = []
    for update in v:
        distance = torch.norm((model_re - update), dim=0) ** 2
        distances = distance[:, None] if not len(distances) else torch.cat((distances, distance[:, None]), dim=1)
    max_distance = torch.max(distances)
    print("new_max_distance:", max_distance)
    del distances

    for i in range(f):
        mal_update = -1. * deepcopy(v[i])
        v[i] = torch.where(prune_mask == 1., (mal_update * factor), model_re)
        v[i] = torch.where(prune_mask == -1., zero_gradient, v[i])
        mal_update = v[i]
        print("before similarity:", torch.dot(torch.squeeze(model_re), torch.squeeze(v[i])) / (torch.norm(torch.squeeze(model_re)) + 1e-9) / (torch.norm(torch.squeeze(v[i])) + 1e-9))
        last_sim = -1.

        counter = 1
        current_boost = 1.
        current_boost_mal = 1.
        while torch.dot(torch.squeeze(model_re), torch.squeeze(mal_update)) / (torch.norm(torch.squeeze(model_re)) + 1e-9) / (torch.norm(torch.squeeze(mal_update)) + 1e-9) < max(0., min_sim) and current_boost < factor and current_boost_mal > 1. / factor:
            if counter % 2 == 0:
                mal_update = torch.where(prune_mask == 1., mal_update * 0.99, mal_update)
                mal_update = torch.where(prune_mask == -1., mal_update * 0.99, mal_update)
                current_boost_mal *= 0.99
                counter += 1
            else:
                mal_update = torch.where(prune_mask == 0., mal_update * 1.01, mal_update)
                current_boost *= 1.01
                counter += 1
            last_sim = torch.dot(torch.squeeze(model_re), torch.squeeze(mal_update)) / (torch.norm(torch.squeeze(model_re)) + 1e-9) / (torch.norm(torch.squeeze(mal_update)) + 1e-9)

        print("final similarity:", last_sim, current_boost, current_boost_mal, counter)

        current_distance = torch.norm(mal_update - model_re, dim=0) ** 2
        print("before distance:", current_distance, max_distance)
        distance_boost = 1.

        if torch.norm(mal_update * 0.99 - model_re, dim=0) ** 2 < torch.norm(mal_update * 1.01 - model_re, dim=0) ** 2:
            distance_boost = 0.99
        else:
            distance_boost = 1.01

        while current_distance >= max_distance and torch.norm(mal_update * distance_boost - model_re, dim=0) ** 2 < current_distance:
            mal_update = mal_update * distance_boost
            current_distance = torch.norm(mal_update - model_re, dim=0) ** 2
        print("after distance:", current_distance, max_distance)

        v[i] = mal_update

    with open("./output/" + log_name + "/modelRe" + ".pkl", 'wb') as file:
        saved_model_re = pickle.dumps(current_model_re)
        file.write(saved_model_re)
    with open("./output/" + log_name + "/malUpdate" + ".pkl", 'wb') as file:
        saved_mal_update = pickle.dumps(torch.mean(torch.cat(v[0:f], dim=1), dim=1).reshape(vi_shape))
        file.write(saved_mal_update)
    with open("./output/" + log_name + "/malMask" + ".pkl", 'wb') as file:
        saved_mal_mask = pickle.dumps(prune_mask)
        file.write(saved_mal_mask)

    return v
