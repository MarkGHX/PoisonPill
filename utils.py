"""
Utility functions for PoisonPill experiments.

Handles argument parsing, data loading, model instantiation, and
data distribution to FL clients with IID/Non-IID splits (Section 5.1).
"""

import argparse
import os
import datetime
import collections
import random

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision import transforms
import numpy as np

import models
import byzantine


def parse_args():
    parser = argparse.ArgumentParser(description="PoisonPill: Circumventing Detection in Federated Learning")

    # Dataset and model
    parser.add_argument("--dataset", type=str, default="FashionMNIST",
                        choices=["FashionMNIST", "MNIST", "CIFAR-10"],
                        help="Dataset to use")
    parser.add_argument("--net", type=str, default="cnn",
                        choices=["cnn", "alexnet", "vgg11"],
                        help="Model architecture")

    # FL system configuration (Section 5.1)
    parser.add_argument("--nworkers", type=int, default=50,
                        help="Total number of FL clients")
    parser.add_argument("--nbyz", type=int, default=10,
                        help="Number of Byzantine/malicious clients")
    parser.add_argument("--niter", type=int, default=2500,
                        help="Number of FL communication rounds")
    parser.add_argument("--local_iter", type=int, default=1,
                        help="Number of local training iterations per round")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Local training batch size")
    parser.add_argument("--lr", type=float, default=0.5,
                        help="Learning rate")
    parser.add_argument("--bias", type=float, default=0.5,
                        help="Degree of non-IID data distribution (0.1=IID, 0.5=non-IID)")
    parser.add_argument("--server_pc", type=int, default=100,
                        help="Number of data samples held by the server (for FLTrust)")
    parser.add_argument("--p", type=float, default=0.1,
                        help="Bias probability for server data sampling")
    parser.add_argument("--c", type=float, default=1.0,
                        help="Client participation rate per round")

    # Attack configuration
    parser.add_argument("--byz_type", type=str, default="no",
                        choices=["no", "trim_attack", "krum_attack", "sign_flip",
                                 "minmax_agnostic", "label_flipped"],
                        help="Baseline attack type")
    parser.add_argument("--poison_pill", action="store_true",
                        help="Enable PoisonPill augmentation on top of baseline attack")
    parser.add_argument("--pattern", type=str, default="allmax",
                        choices=["allmax", "oneallmax", "convmax", "fcmax",
                                 "convonemax", "fconemax"],
                        help="Dynamic pattern for pill search (Table 7, Appendix F)")
    parser.add_argument("--pill_bias", type=str, default="all",
                        choices=["all", "neuron"],
                        help="Bias terms that belong to the pill: 'all' = every bias "
                             "term of the model; 'neuron' = only the bias terms of "
                             "the neurons selected for the pill")

    # Defense/aggregation
    parser.add_argument("--aggregation", type=str, default="fedavg",
                        choices=["fedavg", "fltrust", "mkrum", "bulyan", "median",
                                 "trim", "fldetector", "DnC", "flame"],
                        help="Server-side aggregation rule (Section 5.1)")

    # PoisonPill hyperparameters (Section 4)
    parser.add_argument("--sim_threshold", type=float, default=0.4,
                        help="SimAdjust similarity threshold (Algorithm 2)")
    parser.add_argument("--dist_threshold", type=float, default=0.94,
                        help="Adaptive search trigger threshold (Eq. 3)")
    parser.add_argument("--pill_target_value", type=float, default=20.0,
                        help="MSE target value for pill poisoning stage")
    parser.add_argument("--extra_train_epochs", type=int, default=5,
                        help="Extra local training epochs for pill poisoning (Section 4.3)")

    # Infrastructure
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    parser.add_argument("--nrepeats", type=int, default=0, help="Random seed")
    parser.add_argument("--repeat_running", type=int, default=1,
                        help="Number of repeated runs for statistical significance")
    parser.add_argument("--BN", type=bool, default=False,
                        help="Enable batch normalization statistics aggregation")

    # Legacy parameters (kept for backward compatibility)
    parser.add_argument("--prune_ratio", type=float, default=0.0)
    parser.add_argument("--mal_boost", type=int, default=4)
    parser.add_argument("--mask_type", type=str, default="normal")
    parser.add_argument("--layerwise_prune", type=int, default=1)
    parser.add_argument("--rr", type=int, default=1)
    parser.add_argument("--gradient_mask", type=int, default=0)
    parser.add_argument("--mask_base", type=str, default="malicious")

    return parser.parse_args()


def clip_gradient(optimizer, grad_clip):
    """Clip gradients to avoid explosion during local training."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def load_data(dataset):
    """Load train and test datasets.

    Args:
        dataset: One of "FashionMNIST", "MNIST", "CIFAR-10"

    Returns:
        train_data, test_data: DataLoader objects
    """
    if dataset == 'FashionMNIST':
        train_data = DataLoader(
            torchvision.datasets.FashionMNIST(root='./data/', train=True, download=True,
                                               transform=transforms.ToTensor()),
            60000, drop_last=True, shuffle=True)
        test_data = DataLoader(
            torchvision.datasets.FashionMNIST(root='./data/', train=False, download=True,
                                               transform=transforms.ToTensor()),
            250, drop_last=True, shuffle=False)
    elif dataset == 'MNIST':
        train_data = DataLoader(
            torchvision.datasets.MNIST(root='./data/', train=True, download=True,
                                        transform=transforms.ToTensor()),
            60000, drop_last=True, shuffle=True)
        test_data = DataLoader(
            torchvision.datasets.MNIST(root='./data/', train=False, download=True,
                                        transform=transforms.ToTensor()),
            250, drop_last=True, shuffle=False)
    elif dataset == 'CIFAR-10':
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        train_transform = transforms.Compose([transforms.ToTensor(), normalize])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train_data = DataLoader(
            torchvision.datasets.CIFAR10(root='./data/', train=True, download=True,
                                          transform=train_transform),
            50000, drop_last=True, shuffle=True)
        test_data = DataLoader(
            torchvision.datasets.CIFAR10(root='./data/', train=False, download=True,
                                          transform=test_transform),
            250, drop_last=True, shuffle=False)
    else:
        raise NotImplementedError(f"Dataset {dataset} not supported")
    return train_data, test_data


def get_net(net_type):
    """Instantiate a model by name.

    Args:
        net_type: One of "cnn", "alexnet", "vgg11"

    Returns:
        Initialized model on CPU
    """
    if net_type == 'cnn':
        return models.CNN().cpu()
    elif net_type == 'alexnet':
        return models.AlexNet().cpu()
    elif net_type == 'vgg11':
        return models.VGG11().cpu()
    else:
        raise NotImplementedError(f"Network {net_type} not supported")


def get_byz(byz_type):
    """Get the baseline attack function by name.

    Args:
        byz_type: Attack type string

    Returns:
        Attack function with signature (test_data, v, net, lr, f, ctx, args) -> v
    """
    attack_map = {
        'trim_attack': byzantine.trim_attack,
        'krum_attack': byzantine.krum_attack,
        'sign_flip': byzantine.sign_flip,
        'minmax_agnostic': byzantine.minmax_agnostic,
    }
    return attack_map.get(byz_type, byzantine.no_byz)


def assign_data(train_data, bias, ctx, num_labels=10, num_workers=50,
                server_pc=100, p=0.1, dataset="FashionMNIST", seed=1):
    """Distribute training data to FL clients with IID/Non-IID splits.

    Creates a biased data distribution where each client predominantly
    holds samples from one class. The bias parameter controls the degree
    of non-IID-ness (Section 5.1, Appendix H).

    Args:
        train_data: Full training DataLoader
        bias: Non-IID bias (0.1 = nearly IID, 0.5 = highly non-IID)
        ctx: Device context
        num_labels: Number of classes
        num_workers: Number of FL clients
        server_pc: Number of server-held samples (for FLTrust)
        p: Bias probability for server data class distribution
        dataset: Dataset name (for reshaping)
        seed: Random seed for reproducibility

    Returns:
        server_data, server_label: Server's root dataset
        each_worker_data, each_worker_label: Lists of per-client data/labels
    """
    other_group_size = (1 - bias) / (num_labels - 1)
    worker_per_group = num_workers / num_labels

    each_worker_data = [[] for _ in range(num_workers)]
    each_worker_label = [[] for _ in range(num_workers)]
    server_data = []
    server_label = []

    # Compute server data distribution
    samp_dis = [0 for _ in range(num_labels)]
    num1 = int(server_pc * p)
    samp_dis[1] = num1
    average_num = (server_pc - num1) / (num_labels - 1)
    resid = average_num - np.floor(average_num)
    sum_res = 0.
    for other_num in range(num_labels - 1):
        if other_num == 1:
            continue
        samp_dis[other_num] = int(average_num)
        sum_res += resid
        if sum_res >= 1.0:
            samp_dis[other_num] += 1
            sum_res -= 1
    samp_dis[num_labels - 1] = server_pc - np.sum(samp_dis[:num_labels - 1])

    server_counter = [0 for _ in range(num_labels)]

    # Reshape functions by dataset
    reshape_map = {
        "FashionMNIST": lambda x: x.reshape(1, 1, 28, 28),
        "MNIST": lambda x: x.reshape(1, 1, 28, 28),
        "CIFAR-10": lambda x: x.reshape(1, 3, 32, 32),
    }
    reshape_fn = reshape_map.get(dataset)
    if reshape_fn is None:
        raise NotImplementedError(f"Dataset {dataset} not supported")

    for _, item in enumerate(train_data):
        data, label = item
        for (x, y) in zip(data, label):
            x = reshape_fn(x.to(ctx))
            y = y.to(ctx).reshape(1)

            y_val = int(y.item())

            upper_bound = y_val * (1. - bias) / (num_labels - 1) + bias
            lower_bound = y_val * (1. - bias) / (num_labels - 1)
            rd = np.random.random_sample()

            if rd > upper_bound:
                worker_group = int(np.floor((rd - upper_bound) / other_group_size) + y_val + 1)
            elif rd < lower_bound:
                worker_group = int(np.floor(rd / other_group_size))
            else:
                worker_group = y_val

            if server_counter[y_val] < samp_dis[y_val]:
                server_data.append(x)
                server_label.append(y)
                server_counter[y_val] += 1
            else:
                rd = np.random.random_sample()
                selected_worker = int(worker_group * worker_per_group + int(np.floor(rd * worker_per_group)))
                each_worker_data[selected_worker].append(x)
                each_worker_label[selected_worker].append(y)

    server_data = torch.cat(server_data, dim=0).cpu()
    server_label = torch.cat(server_label, dim=0).cpu()

    each_worker_data = [torch.cat(w, dim=0).cpu() for w in each_worker_data]
    each_worker_label = [torch.cat(w, dim=0).cpu() for w in each_worker_label]

    # Randomly permute workers for fairness
    random_order = np.random.RandomState(seed=seed).permutation(num_workers)
    each_worker_data = [each_worker_data[i] for i in random_order]
    each_worker_label = [each_worker_label[i] for i in random_order]

    return server_data, server_label, each_worker_data, each_worker_label


def count_num(each_worker_label):
    """Print label distribution per worker (for debugging)."""
    for worker_label in each_worker_label:
        c = collections.Counter(worker_label.cpu().numpy())
        print(c)


def get_log(args):
    """Create log file path based on experiment configuration."""
    if args.bias == 0.1:
        id_flag = "/iid/"
    else:
        id_flag = "/noniid/"

    byz_str = args.byz_type
    if args.poison_pill:
        byz_str = "poisonpill_" + byz_str + "_" + args.pattern

    path = "./log/" + args.dataset + id_flag + byz_str + "/" + args.aggregation + "/"
    if not os.path.exists(path):
        os.makedirs(path)

    log_info = str(args.nworkers) + '_' + str(args.nbyz) + '_' + str(args.bias) + '_' + str(args.p) + '_'
    timestr = datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S")

    log_path = path + "log_" + log_info + timestr + ".txt"
    if not os.path.exists(log_path):
        open(log_path, 'w').close()

    return log_path
