"""
PoisonPill: Circumventing Detection in Federated Learning (AAAI 2026)

Main federated learning training loop with PoisonPill attack augmentation.

Usage examples:
  # Baseline attack (no PoisonPill):
  python main.py --dataset FashionMNIST --net cnn --aggregation fltrust \\
      --byz_type sign_flip --nworkers 50 --nbyz 10 --bias 0.5

  # PoisonPill-enhanced attack:
  python main.py --dataset FashionMNIST --net cnn --aggregation fltrust \\
      --byz_type sign_flip --poison_pill --pattern allmax \\
      --nworkers 50 --nbyz 10 --bias 0.5

Paper: https://github.com/MarkGHX/PoisonPill
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch
torch.set_num_threads(2)
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import time
import pickle
from copy import deepcopy

import attack
import aggregation
import utils
import poison_pill


def train(net, data, label, ctx, args):
    """Standard local training for a benign FL client.

    Args:
        net: Global model
        data: Client's local data
        label: Client's local labels
        ctx: Device context
        args: Experiment arguments

    Returns:
        List of per-parameter update tensors: (param_before - param_after) / lr
    """
    model_dict = net.state_dict()
    local_net = utils.get_net(args.net).to(ctx)
    local_net.load_state_dict(model_dict)
    optimizer = optim.SGD(local_net.parameters(), lr=args.lr)

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_1 = [model_dict[key] for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        param_1 = [param.data.clone() for param in net.parameters()]

    for _ in range(args.local_iter):
        minibatch = np.random.choice(list(range(data.shape[0])),
                                     size=args.batch_size, replace=False)
        optimizer.zero_grad()
        output = local_net(data[minibatch])
        loss = F.nll_loss(output, label[minibatch])
        loss.backward(retain_graph=True)
        utils.clip_gradient(optimizer=optimizer, grad_clip=1e-2)
        optimizer.step()

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_2 = [model_dict[key] for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        param_2 = [param.data.clone() for param in local_net.parameters()]

    res = [(param_1[i] - param_2[i]) / args.lr for i in range(len(param_2))]
    del local_net, param_1, param_2
    return res


def aux_train(net, data, label, ctx, args):
    """Auxiliary model training for PoisonPill.

    Trains an extra model on the compromised clients' pooled data for
    5x local iterations (Algorithm 1, lines 3-7). Its update is the base
    update that the existing attack works on in the pill poisoning stage
    (Section 4.3) and it bounds the disconnection update (Section 4.4).

    Args:
        net: Global model
        data: Aggregated compromised client data
        label: Aggregated compromised labels
        ctx: Device context
        args: Experiment arguments

    Returns:
        Auxiliary update tensor (flattened)
    """
    model_dict = net.state_dict()
    local_net = utils.get_net(args.net).to(ctx)
    local_net.load_state_dict(model_dict)
    optimizer = optim.SGD(local_net.parameters(), lr=args.lr)

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_1 = [model_dict[key] for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        param_1 = [param.data.clone() for param in net.parameters()]

    for _ in range(5 * args.local_iter):
        minibatch = np.random.choice(list(range(data.shape[0])),
                                     size=args.batch_size, replace=False)
        optimizer.zero_grad()
        output = local_net(data[minibatch])
        loss = F.nll_loss(output, label[minibatch])
        loss.backward(retain_graph=True)
        utils.clip_gradient(optimizer=optimizer, grad_clip=1e-2)
        optimizer.step()

    if args.BN:
        model_dict = deepcopy(local_net.state_dict())
        param_2 = [model_dict[key] for key in model_dict.keys()
                    if "num_batches_tracked" not in key]
    else:
        param_2 = [param.data.clone() for param in local_net.parameters()]

    res = [(param_1[i] - param_2[i]) / args.lr for i in range(len(param_2))]
    del local_net, param_1, param_2
    return res


def mal_train(client_id, net, data, label, ori_data, ori_label, ctx, args):
    """Malicious client training dispatcher.

    Two paths when PoisonPill is enabled:
    1. Data poisoning (label_flipped + PoisonPill): local pill construction +
       poisoning + injection + SimAdjust. Attack fully handled locally.
    2. Model poisoning (sign_flip/trim/krum/minmax + PoisonPill): normal local
       training. The actual attack (pill mask + baseline attack + DistAdjust)
       happens at aggregation time via poison_pill_byz().
    3. No PoisonPill: standard training on (possibly label-flipped) data.

    Args:
        client_id: Client index
        net: Global model
        data: Client's training data (label-flipped if byz_type=label_flipped)
        label: Client's labels
        ori_data: Original clean data
        ori_label: Original labels
        ctx: Device context
        args: Experiment arguments

    Returns:
        Malicious model update (list of per-parameter tensors)
    """
    if args.poison_pill and args.byz_type == "label_flipped":
        # Path 1: data poisoning — local pill construction + poisoning + SimAdjust
        return poison_pill.poison_pill_local_attack(
            client_id, net, data, label, ori_data, ori_label, ctx, args)
    else:
        # Path 2 (model poisoning + PoisonPill) or Path 3 (no PoisonPill):
        # Standard local training. For model poisoning + PoisonPill, the actual
        # attack is applied at aggregation time by poison_pill_byz().
        return train(net, data, label, ctx, args)


def evaluate_accuracy(data_iterator, net, ctx, args):
    """Evaluate global model accuracy on test data."""
    correct = 0
    with torch.no_grad():
        net.eval()
        for data, target in data_iterator:
            data, target = data.to(ctx), target.to(ctx)
            output = net(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    correct = 1. * correct / len(data_iterator.dataset)
    net.train()
    return correct


def main(args):
    """Main FL training loop."""
    log_name = poison_pill._get_log_name(args)
    os.makedirs(os.path.join("./output", log_name), exist_ok=True)

    with open(os.path.join("./output", log_name, "acc.txt"), 'w') as f:
        f.write(log_name + '\n')

    # Device setup
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    ctx = device

    # Model setup
    net = utils.get_net(args.net)
    net.to(ctx)

    num_classes = 10
    byz = utils.get_byz(args.byz_type)
    num_workers = args.nworkers
    nbyz = args.nbyz
    niter = args.niter

    log_file = utils.get_log(args)

    # Seed setup
    seed = args.nrepeats
    if seed > 0:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    # Data loading and distribution
    train_data, test_data = utils.load_data(args.dataset)
    server_data, server_label, each_worker_data, each_worker_label = utils.assign_data(
        train_data, args.bias, ctx, num_labels=num_classes,
        num_workers=num_workers, server_pc=args.server_pc,
        p=args.p, dataset=args.dataset, seed=seed)

    original_worker_data = deepcopy(each_worker_data)
    original_worker_label = deepcopy(each_worker_label)

    mal_clients = list(range(nbyz))

    # Apply label flipping to malicious clients' data.
    # Only for data poisoning attacks (label_flipped). Model poisoning attacks
    # (sign_flip, trim, krum, minmax) do NOT flip labels — they manipulate
    # model updates at aggregation time instead.
    # Only for data poisoning attacks — model poisoning attacks don't flip labels.
    if args.byz_type == "label_flipped":
        labels = list(range(num_classes))
        each_worker_data, each_worker_label = attack.LF_attack(
            each_worker_data, each_worker_label,
            attack.set_lfa_labels(labels, type=1), mal_clients, ctx)

    # FLDetector state
    if args.aggregation == "fldetector":
        mal_score = np.zeros((1, args.nworkers))
        weight_record, grad_record, old_grad_list = [], [], []
        last_weight, last_grad = None, None

    # --- Main training loop ---
    test_acc_list = []
    for e in range(niter):
        grad_list = []

        # Local training for all clients
        for client_id in range(num_workers):
            if client_id in mal_clients:
                grad_list.append(mal_train(
                    client_id, net,
                    each_worker_data[client_id].to(ctx),
                    each_worker_label[client_id].to(ctx),
                    original_worker_data[client_id].to(ctx),
                    original_worker_label[client_id].to(ctx),
                    ctx, args))
            else:
                grad_list.append(train(
                    net,
                    each_worker_data[client_id].to(ctx),
                    each_worker_label[client_id].to(ctx),
                    ctx, args))

        # Auxiliary training for PoisonPill (extra training on compromised data)
        if args.poison_pill:
            mal_all_data = torch.cat([each_worker_data[mid] for mid in mal_clients], 0)
            mal_all_label = torch.cat([each_worker_label[mid] for mid in mal_clients], 0)
            aux_grad = aux_train(net, mal_all_data.to(ctx), mal_all_label.to(ctx), ctx, args)
            aux_grad = torch.cat([xx.reshape((-1, 1)) for xx in aux_grad], dim=0)
            with open(os.path.join("./output", log_name, "aux.pkl"), 'wb') as f:
                f.write(pickle.dumps(aux_grad))

        # Flatten gradients for aggregation
        grad_list = [torch.cat([xx.reshape((-1, 1)) for xx in x], dim=0)
                     for x in grad_list]

        # Apply Byzantine attack at aggregation time
        if args.poison_pill and args.byz_type != "label_flipped":
            # Model poisoning + PoisonPill:
            # Pill mask construction + the attack named by --byz_type
            # (sign_flip, trim_attack, krum_attack, minmax_agnostic) on the pill
            # + SimAdjust + DistAdjust all happen here at aggregation time.
            grad_list = poison_pill.poison_pill_byz(
                test_data, grad_list, net, args.lr, nbyz, ctx, args)
        elif args.poison_pill and args.byz_type == "label_flipped":
            # Data poisoning + PoisonPill:
            # Attack was fully handled locally in mal_train. No aggregation attack.
            pass
        else:
            # No PoisonPill: apply baseline model poisoning attack
            grad_list = byz(test_data, grad_list, net, args.lr, nbyz, ctx, args)

        # Client subsampling
        if args.c < 1.0:
            random_client = np.random.choice(
                list(range(len(grad_list))),
                size=int(args.c * len(grad_list)), replace=False)
            grad_list = [grad_list[i] for i in random_client]

        # --- Server aggregation ---
        t1 = time.time()

        if args.aggregation == "fedavg":
            model_dict = aggregation.fedavg(grad_list, net, args)

        elif args.aggregation == "fltrust":
            server_grad = torch.cat([xx.reshape((-1, 1)) for xx in
                                     train(net, server_data.to(ctx), server_label.to(ctx), ctx, args)], dim=0)
            grad_list.append(server_grad)
            model_dict = aggregation.fltrust(e, grad_list, net, ctx, args)

        elif args.aggregation == "trim":
            model_dict = aggregation.trim(grad_list, net, args)

        elif args.aggregation == "median":
            model_dict = aggregation.median(grad_list, net, args)

        elif args.aggregation == "mkrum":
            model_dict = aggregation.multikrum(grad_list, net, args)

        elif args.aggregation == "bulyan":
            model_dict = aggregation.bulyan(grad_list, net, args)

        elif args.aggregation == "DnC":
            model_dict = aggregation.DnC(grad_list, net, args)

        elif args.aggregation == "flame":
            model_dict = aggregation.flame(e, grad_list, net, ctx, args)

        elif args.aggregation == "fldetector":
            model_dict, mal_score, weight_record, grad_record, old_grad_list, last_weight, last_grad = \
                aggregation.fldetector(e, grad_list, mal_score, weight_record,
                                       grad_record, old_grad_list, last_weight,
                                       last_grad, net, ctx, args)

        t2 = time.time()

        # Update global model
        net.load_state_dict(model_dict)
        grad_list = []

        # Evaluate and log
        if e % 10 == 0:
            test_accuracy = evaluate_accuracy(test_data, net, ctx, args)
            test_acc_list.append(test_accuracy)

            with open(log_file, 'a') as fo:
                fo.write(f"Iteration {e:04d}. Test_acc {test_accuracy:.4f}\n")
                fo.write(f"Iteration {e:04d}. Time {t2-t1:.4f}\n")

            with open(os.path.join("./output", log_name, "acc.txt"), 'a') as f:
                f.write(f"{test_accuracy}    {1.0 - test_accuracy}\n")

            print(f"Iteration {e:04d}. Test_acc {test_accuracy:.4f}  "
                  f"Error_rate {1.0 - test_accuracy:.4f}  Time {t2-t1:.4f}s")

        # Adaptive search check for PoisonPill (Appendix F, Eq. 3)
        if args.poison_pill:
            mal_mask_path = os.path.join("./output", log_name, "malMask.pkl")
            mal_update_path = os.path.join("./output", log_name, "malUpdate.pkl")
            global_path = os.path.join("./output", log_name, "global.pkl")

            if os.path.exists(mal_update_path) and os.path.exists(global_path) and os.path.exists(mal_mask_path):
                with open(mal_mask_path, 'rb') as f:
                    current_mal_mask = pickle.load(f).to(ctx)
                # Eq. 3 compares the two updates on the pill parameters only
                # (M, mask == 1); everything else is zeroed out.
                with open(mal_update_path, 'rb') as f:
                    current_mal_update = pickle.load(f).reshape(current_mal_mask.shape).to(ctx)
                    current_mal_update = torch.where(
                        current_mal_mask == 1.,
                        current_mal_update,
                        torch.zeros(current_mal_mask.shape).to(ctx))
                with open(global_path, 'rb') as f:
                    current_global_update = pickle.load(f).reshape(current_mal_mask.shape).to(ctx)
                    current_global_update = torch.where(
                        current_mal_mask == 1.,
                        current_global_update,
                        torch.zeros(current_mal_mask.shape).to(ctx))

                poison_pill.check_search_flag(
                    log_name, current_mal_update, current_global_update,
                    args, threshold=args.dist_threshold)

    return test_accuracy, 1.0 - test_accuracy


if __name__ == "__main__":
    args = utils.parse_args()
    args.prune_ratio /= 100.
    print(f"PoisonPill Experiment Configuration:")
    print(f"  Dataset: {args.dataset}, Model: {args.net}")
    print(f"  Workers: {args.nworkers}, Byzantine: {args.nbyz}")
    print(f"  Attack: {args.byz_type}, PoisonPill: {args.poison_pill}")
    if args.poison_pill:
        print(f"  Pattern: {args.pattern}, Pill bias: {args.pill_bias}")
    print(f"  Aggregation: {args.aggregation}")
    print(f"  Bias: {args.bias} ({'IID' if args.bias == 0.1 else 'Non-IID'})")
    print()

    acc_list, err_list = [], []
    for repeat_iter in range(args.repeat_running):
        print(f"=== Run {repeat_iter + 1}/{args.repeat_running} ===")
        acc, err = main(args)
        acc_list.append(acc)
        err_list.append(err)
        print(f"Final: Acc={acc:.4f}, Error={err:.4f}")

        # Clean up per-run output files
        log_name = poison_pill._get_log_name(args)
        output_dir = os.path.join("./output", log_name)
        if os.path.exists(output_dir):
            for name in os.listdir(output_dir):
                fpath = os.path.join(output_dir, name)
                if os.path.isfile(fpath):
                    os.remove(fpath)

    acc_mean, acc_std = np.mean(acc_list), np.std(acc_list)
    err_mean, err_std = np.mean(err_list), np.std(err_list)
    print(f"\nResults over {args.repeat_running} runs:")
    print(f"  Accuracy: {acc_mean:.4f} +/- {acc_std:.4f}")
    print(f"  Error:    {err_mean:.4f} +/- {err_std:.4f}")

    # Save final results
    log_name = poison_pill._get_log_name(args)
    os.makedirs(os.path.join("./output", log_name), exist_ok=True)
    with open(os.path.join("./output", log_name, "err.txt"), 'w') as f:
        f.write(log_name + '\n')
        for i in range(args.repeat_running):
            f.write(f"Run {i}: Err={err_list[i]:.4f}\n")
        f.write(f"{err_mean:.4f}    {err_std:.4f}\n")
