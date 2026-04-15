"""
Mask data structure for model pruning.

Used in pill construction (Section 4.2) to track which parameters belong
to the pill subnetwork vs. the disconnection mask.
Mask values: 1 (pill parameter), 0 (unchanged), -1 (disconnected).
"""

import numpy as np
import torch
import copy


class Mask(dict):
    def __init__(self, other_dict=None):
        super(Mask, self).__init__()
        if other_dict is not None:
            for k, v in other_dict.items():
                self[k] = v

    def __setitem__(self, key, value):
        if not isinstance(key, str) or len(key) == 0:
            raise ValueError('Invalid tensor name: {}'.format(key))
        if isinstance(value, np.ndarray):
            value = torch.as_tensor(value)
        if not isinstance(value, torch.Tensor):
            raise ValueError('value for key {} must be torch Tensor or numpy ndarray.'.format(key))
        if ((value != 0) & (value != 1) & (value != -1)).any():
            raise ValueError('All entries must be 0, 1 or -1.')
        super(Mask, self).__setitem__(key, value)

    @staticmethod
    def ones_like(model: torch.nn.Module) -> 'Mask':
        mask = Mask()
        for name in model.prunable_layer_names:
            mask[name] = torch.ones(list(model.state_dict()[name].shape))
        return mask

    @staticmethod
    def zeros_like(model: torch.nn.Module) -> 'Mask':
        mask = Mask()
        for name in model.prunable_layer_names:
            mask[name] = torch.zeros(list(model.state_dict()[name].shape))
        return mask

    def complete(self, model: torch.nn.Module) -> 'Mask':
        """Fill non-prunable layers with ones (pass-through)."""
        mask = Mask()
        for name, param in model.named_parameters():
            if name in model.prunable_layer_names:
                mask[name] = self[name]
            else:
                mask[name] = torch.ones(list(model.state_dict()[name].shape))
        return mask

    def numpy(self):
        return {k: v.cpu().numpy() for k, v in self.items()}

    def to_cuda(self, ctx):
        return {k: v.to(ctx) for k, v in self.items()}

    @property
    def complementary(self):
        clone_self = copy.deepcopy(self)
        return Mask({k: torch.where(v == 0, 1, 0) for k, v in clone_self.items()})

    @property
    def sparsity(self):
        """Return the percent of weights that have been pruned as a decimal."""
        unpruned = torch.sum(torch.tensor([torch.sum(v) for v in self.values()]))
        total = torch.sum(torch.tensor([torch.sum(torch.ones_like(v)) for v in self.values()]))
        return 1 - unpruned.float() / total.float()

    @property
    def density(self):
        return 1 - self.sparsity
