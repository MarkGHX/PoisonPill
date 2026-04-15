"""
Data poisoning attacks for federated learning.

Implements label flipping attacks used as the data poisoning component
during pill poisoning (Section 4.3). Label flipping is applied to the
compromised clients' local data before local training.
"""

import torch
import numpy as np


def LF_attack(each_worker_data, each_worker_label, flip_labels, mal_clients, ctx, type=1):
    """Apply label flipping attack to malicious clients' data.

    Args:
        each_worker_data: List of data tensors per worker
        each_worker_label: List of label tensors per worker
        flip_labels: Dict mapping source_label -> target_label
        mal_clients: List of malicious client indices
        ctx: Device context
        type: 0 = keep only flipped samples, 1 = flip all labels (default)
    """
    if type == 0:
        for client in mal_clients:
            client_index, each_worker_label[client] = label_flip(
                each_worker_data[client],
                each_worker_label[client].cpu().numpy(),
                flip_labels)
            each_worker_data[client] = each_worker_data[client][client_index]
            each_worker_label[client] = torch.Tensor(each_worker_label[client]).long().to(ctx)
    else:
        for client in mal_clients:
            each_worker_label[client] = torch.Tensor(
                label_flip_next(each_worker_label[client].cpu().numpy(), flip_labels)
            ).long().to(ctx)

    return each_worker_data, each_worker_label


def set_lfa_labels(label_list, flip_labels=None, type=0):
    """Set up label flipping mapping.

    Args:
        label_list: List of all possible labels
        flip_labels: Custom flip mapping (optional)
        type: 0 = single pair (2->7), 1 = reverse all labels

    Returns:
        Dictionary mapping source labels to target labels
    """
    if flip_labels is None:
        if type == 0:
            flip_labels_return = {2: 7}
        else:
            flip_labels_return = {
                label: label_list[len(label_list) - index - 1]
                for index, label in enumerate(label_list)
            }
    else:
        flip_labels_return = flip_labels
    return flip_labels_return


def label_flip(client_data, data, flip_labels, poison_percent=-1):
    """Flip labels for specified source->target pairs.

    Args:
        client_data: Client's data tensor (used for indexing)
        data: Label array to flip
        flip_labels: Dict of source_label -> target_label
        poison_percent: Fraction of samples to poison (-1 = all)

    Returns:
        client_index: Indices of flipped samples
        data: Modified label list
    """
    data = list(data)
    client_index = []
    for source_label, target_label in flip_labels.items():
        total_occurences = len([1 for label in data if label == source_label])
        poison_count = poison_percent * total_occurences

        if poison_percent == -1:
            for i in range(len(data)):
                if data[i] == source_label:
                    client_index.append(i)
            data = [target_label for label in data if label == source_label]
        else:
            label_poisoned = 0
            for index, _ in enumerate(data):
                if data[index] == source_label:
                    data[index] = target_label
                    label_poisoned += 1
                if label_poisoned >= poison_count:
                    break

    return client_index, data


def label_flip_next(data, flip_labels, poison_percent=1.0):
    """Flip all labels according to the mapping.

    Args:
        data: Label array
        flip_labels: Dict of source_label -> target_label
        poison_percent: Fraction of samples to poison (1.0 = all)

    Returns:
        Modified label list
    """
    data = list(data)
    poison_count = poison_percent * len(data)
    if poison_percent == -1:
        poison_count = len(data)

    label_poisoned = 0
    for index, _ in enumerate(data):
        if data[index] in flip_labels.keys():
            data[index] = flip_labels[data[index]]
            label_poisoned += 1
        if label_poisoned >= poison_count:
            break

    return data
