"""
Neuron selection and replacement utilities for pill construction.

Implements the layer-wise search (Step 2) and neuron pairing (Step 3) of the
approximate max pill search algorithm described in Section 4.2 and Appendix E.

Key operations:
- load_*:    Copy selected neurons from target model into narrow pill model
- replace_*: Inject pill neurons back into target model, producing a mask
             that marks pill (1), disconnected (-1), and unchanged (0) params
"""

import torch
import numpy as np
import random


def load_Conv2d(A, B, v=None, last_v=None, replace_bias=True, disconnect=True,
                randomly_select=False, minimal_select=False, maximal_select=True,
                last_vs=None, vs=None):
    """Load selected neurons from Conv2d layer A into narrow layer B.

    Args:
        A: Target model's Conv2d layer (source)
        B: Narrow pill model's Conv2d layer (destination)
        v: Number of output neurons to select (default: B's output channels)
        last_v: Number of input neurons from previous layer (default: B's input channels)
        maximal_select: If True, select neurons with largest weight magnitudes
                       (approximate max pill search, Section 4.2)
        last_vs: Indices of neurons selected at the previous layer
        vs: Force specific neuron indices (used when reloading stored pill)

    Returns:
        vs: Indices of neurons selected at this layer
    """
    if v is None:
        v = B.weight.shape[0]
    if last_v is None:
        last_v = B.weight.shape[1]

    if last_vs is not None:
        assert len(last_vs) == last_v
    else:
        last_vs = list(range(last_v))

    if vs is not None:
        assert len(vs) == v
    elif randomly_select:
        vs = random.sample(range(A.weight.shape[0]), v)
    elif minimal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=False)
        vs = idx.cpu().numpy()[:v]
    elif maximal_select:
        # Step 2 of approximate max pill search: select top-v neurons by magnitude
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=True)
        vs = idx.cpu().numpy()[:v]
    else:
        vs = list(range(v))

    # Copy selected neurons from target to pill model
    B.weight.data[:v, :last_v] = A.weight.data[np.ix_(vs, last_vs)].clone()
    if replace_bias and B.bias is not None:
        B.bias.data[:v] = A.bias.data[vs].clone()

    return vs


def load_Linear(A, B, v=None, last_v=None, replace_bias=True, disconnect=True,
                randomly_select=False, minimal_select=False, maximal_select=True,
                last_vs=None, vs=None):
    """Load selected neurons from Linear layer A into narrow layer B.

    Same interface as load_Conv2d but for fully-connected layers.
    """
    if v is None:
        v = B.weight.shape[0]
    if last_v is None:
        last_v = B.weight.shape[1]

    if last_vs is not None:
        assert len(last_vs) == last_v
    else:
        last_vs = list(range(last_v))

    if vs is not None:
        assert len(vs) == v
    elif randomly_select:
        vs = random.sample(range(A.weight.shape[0]), v)
    elif minimal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=False)
        vs = idx.cpu().numpy()[:v]
    elif maximal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=True)
        vs = idx.cpu().numpy()[:v]
    else:
        vs = list(range(v))

    B.weight.data[:v, :last_v] = A.weight.data[np.ix_(vs, last_vs)].clone()
    if replace_bias and B.bias is not None:
        B.bias.data[:v] = A.bias.data[vs].clone()

    return vs


def replace_Conv2d(A, B, v=None, last_v=None, replace_bias=True, disconnect=True,
                   randomly_select=False, minimal_select=False, maximal_select=True,
                   last_vs=None, vs=None, boost=1.0):
    """Inject pill neurons from narrow layer B back into target layer A.

    This implements Step 4 (Pill Mask Construction) of the pill search algorithm.
    Creates two masks: M (pill mask) and M_disc (disconnection mask).

    Args:
        A: Target model's Conv2d layer (destination, modified in-place)
        B: Narrow pill model's Conv2d layer (source)
        boost: Scaling factor for pill parameters

    Returns:
        vs: Selected neuron indices
        weight_mask: Mask tensor (-1=disconnected, 1=pill, 0=unchanged)
        bias_mask: Mask tensor for biases
    """
    if v is None:
        v = B.weight.shape[0]
    if last_v is None:
        last_v = B.weight.shape[1]

    weight_mask = torch.zeros(A.weight.shape)
    bias_mask = torch.zeros(A.bias.shape) if A.bias is not None else None

    if last_vs is not None:
        assert len(last_vs) == last_v
    else:
        last_vs = list(range(last_v))

    if vs is not None:
        assert len(vs) == v
    elif randomly_select:
        vs = random.sample(range(A.weight.shape[0]), v)
    elif minimal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=False)
        vs = idx.cpu().numpy()[:v]
    elif maximal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=True)
        vs = idx.cpu().numpy()[:v]
    else:
        vs = list(range(v))

    # Disconnect: zero out pill-related connections (M_disc in the paper)
    if disconnect:
        A.weight.data[vs, :] = 0
        A.weight.data[:, last_vs] = 0
        weight_mask[vs, :] = -1.
        weight_mask[:, last_vs] = -1.

    # Replace: inject pill parameters (M in the paper)
    A.weight.data[np.ix_(vs, last_vs)] = B.weight.data[:v, :last_v] * boost
    weight_mask[np.ix_(vs, last_vs)] = 1.
    if replace_bias and A.bias is not None:
        A.bias.data[vs] = B.bias.data[:v] * boost
        bias_mask[vs] = 1.

    return vs, weight_mask, bias_mask


def replace_Linear(A, B, v=None, last_v=None, replace_bias=True, disconnect=True,
                   randomly_select=False, minimal_select=False, maximal_select=True,
                   last_vs=None, vs=None, boost=1.0):
    """Inject pill neurons from narrow Linear layer B back into target layer A.

    Same interface as replace_Conv2d but for fully-connected layers.
    """
    if v is None:
        v = B.weight.shape[0]
    if last_v is None:
        last_v = B.weight.shape[1]

    weight_mask = torch.zeros(A.weight.shape)
    bias_mask = torch.zeros(A.bias.shape) if A.bias is not None else None

    if last_vs is not None:
        assert len(last_vs) == last_v
    else:
        last_vs = list(range(last_v))

    if vs is not None:
        assert len(vs) == v
    elif randomly_select:
        vs = random.sample(range(A.weight.shape[0]), v)
    elif minimal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=False)
        vs = idx.cpu().numpy()[:v]
    elif maximal_select:
        sum = torch.abs(A.weight.data[:, last_vs])
        while len(sum.shape) > 1:
            sum = torch.sum(sum, dim=-1)
        _, idx = torch.sort(sum, descending=True)
        vs = idx.cpu().numpy()[:v]
    else:
        vs = list(range(v))

    if disconnect:
        A.weight.data[vs, :] = 0
        A.weight.data[:, last_vs] = 0
        weight_mask[vs, :] = -1.
        weight_mask[:, last_vs] = -1.

    A.weight.data[np.ix_(vs, last_vs)] = B.weight.data[:v, :last_v] * boost
    weight_mask[np.ix_(vs, last_vs)] = 1.
    if replace_bias and A.bias is not None:
        A.bias.data[vs] = B.bias.data[:v] * boost
        bias_mask[vs] = 1.

    return vs, weight_mask, bias_mask
