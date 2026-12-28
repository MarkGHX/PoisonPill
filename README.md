# Poisoning with A Pill: Circumventing Detection in Federated Learning

[![CC BY 4.0][cc-by-shield]][cc-by]
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.0+-red.svg)](https://pytorch.org/)

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://i.creativecommons.org/l/by/4.0/88x31.png
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg

---

Table of Contents
---
- [Poisoning with A Pill: Circumventing Detection in Federated Learning](#poisoning-with-a-pill-circumventing-detection-in-federated-learning)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Code Implementation](#code-implementation)
    - [Code Structure](#code-structure)
    - [Running the Code](#running-the-code)
  - [Cite Our Work](#cite-our-work)

## Overview
- This is the official implementation for **AAAI 2026** paper "Poisoning with A Pill: Circumventing Detection in Federated Learning".
- [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/39290)] | [[extended version](https://arxiv.org/abs/2407.15389)] | [[poster](https://ojs.aaai.org/index.php/AAAI/article/view/39290/47840)]

<img src="imgs/Overview.PNG" width="900px"/>

Federated learning (FL) protects data privacy by enabling distributed model training without direct access to client data. However, its distributed nature makes it vulnerable to model and data poisoning attacks. While numerous defenses filter malicious clients using statistical metrics, they overlook the role of model redundancy, where not all parameters contribute equally to the model and attack performance. Current attacks manipulate all model parameters uniformly, making them more detectable, while defenses focus on the overall statistics of client updates, leaving gaps for more sophisticated attacks. We propose an attack-agnostic augmentation method to enhance the stealthiness and effectiveness of existing poisoning attacks in FL, exposing flaws in current defenses and highlighting the need for fine-grained FL security. Our three-stage methodology, including *pill construction*, *pill poisoning*, and *pill injection*, injects poison into a compact subnet (*i.e.*, pill) of the global model during the iterative FL training. Experimental results show that FL poisoning attacks enhanced by our method can bypass 8 state-of-the-art (SOTA) defenses, gaining an up to 7x error rate increase, as well as on average a more than 2x error rate increase on both IID and non-IID data, in both cross-silo and cross-device FL systems.

PoisonPill is an attack augmentation method that enhances existing FL poisoning attacks by constructing a narrow subnetwork (pill) within the global model. The method follows a three-stage pipeline:
1. **Pill Construction** (Section 4.2): Identify critical neurons using the approximate max pill search algorithm.
2. **Pill Poisoning** (Section 4.3): Apply existing FL poisoning attacks to the selected pill.
3. **Pill Injection** (Section 4.4): Inject the poisoned pill into the benign update with SimAdjust and DistAdjust for stealthiness.

## Code Implementation

### Code Structure

```
PoisonPill/
├── main.py                  # FL training loop (entry point)
├── poison_pill.py           # PoisonPill augmentation (core method)
├── models.py                # Model architectures (CNN, AlexNet, VGG11)
├── aggregation.py           # Byzantine-robust aggregation methods
├── byzantine.py             # Baseline Byzantine attacks
├── attack.py                # Data poisoning (label flipping)
├── utils.py                 # Argument parsing, data loading, helpers
├── requirements.txt
├── pill/
│   ├── pill_models.py       # Narrow pill blueprint models
│   └── pill_utils.py        # Neuron selection & replacement utilities
├── pruning/
│   ├── mask.py              # Mask data structure
│   └── pruned_model.py      # Pruned model wrapper
└── scripts/
    ├── run_all.sh            # Run all main-text experiments
    ├── run_fmnist.sh         # FashionMNIST experiments (Tables 1 & 2)
    ├── run_cifar10.sh        # CIFAR-10 experiments (Table 3)
    └── collect_results.py    # Aggregate results across patterns
```

**Key design**: PoisonPill acts as a **wrapper** around existing attacks. The `--poison_pill` flag enables the augmentation on top of any baseline attack:

| Component | Description |
|---|---|
| `poison_pill.py` | Core PoisonPill method: pill construction, poisoning, injection, SimAdjust, DistAdjust |
| `pill/pill_models.py` | Narrow pill blueprints for CNN, AlexNet, VGG11 (Tables 4-5) |
| `pill/pill_utils.py` | Approximate max pill search: neuron selection & replacement |
| `byzantine.py` | 4 baseline attacks: Sign-Flipping, Trim, Krum, Min-Max |
| `aggregation.py` | 7 defenses: FedAvg, FLTrust, Multi-Krum, Bulyan, Median, Trim, FLDetector |

**Six dynamic patterns** (Table 7) control the pill search strategy:
| Pattern | FE (Conv) Layers | CLS (FC) Layers |
|---|---|---|
| `allmax` | Adaptive | Adaptive |
| `oneallmax` | One-time | One-time |
| `convmax` | Adaptive | Repeated |
| `fcmax` | Repeated | Adaptive |
| `convonemax` | One-time | Adaptive |
| `fconemax` | Adaptive | One-time |

---

### Running the Code

**1. Set up your environment:**
```bash
conda create -n pill python=3.12
conda activate pill
# Install PyTorch (adjust for your CUDA version, see https://pytorch.org/get-started/)
pip install torch torchvision
# Install other dependencies
pip install scikit-learn hdbscan pyyaml psutil numpy
```

**2. Quick start — run a single experiment:**

```bash
# Baseline attack (no PoisonPill)
python main.py --dataset FashionMNIST --net cnn --aggregation fltrust \
    --byz_type sign_flip --nworkers 50 --nbyz 10 --bias 0.5 --gpu 0

# PoisonPill-enhanced attack
python main.py --dataset FashionMNIST --net cnn --aggregation fltrust \
    --byz_type sign_flip --poison_pill --pattern allmax \
    --nworkers 50 --nbyz 10 --bias 0.5 --gpu 0
```

**3. Reproduce paper results:**

```bash
# Table 1 & 2: FashionMNIST experiments
bash scripts/run_fmnist.sh [GPU_ID]

# Table 3: CIFAR-10 experiments
bash scripts/run_cifar10.sh [GPU_ID]

# All main-text experiments
bash scripts/run_all.sh [GPU_ID]
```

**4. Collect and aggregate results:**

The paper reports the **maximum error rate** across all 6 dynamic patterns for each (attack, defense, data distribution) combination. Use the collection script to aggregate:

```bash
python scripts/collect_results.py
```

This outputs a summary table and writes per-pattern results to `results.csv`.

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `FashionMNIST` | Dataset: `FashionMNIST`, `MNIST`, `CIFAR-10` |
| `--net` | `cnn` | Model: `cnn`, `alexnet`, `vgg11` |
| `--aggregation` | `fedavg` | Defense: `fedavg`, `fltrust`, `mkrum`, `bulyan`, `median`, `trim`, `fldetector` |
| `--byz_type` | `no` | Attack: `no`, `sign_flip`, `trim_attack`, `krum_attack`, `minmax_agnostic`, `label_flipped` |
| `--poison_pill` | `False` | Enable PoisonPill augmentation |
| `--pattern` | `allmax` | Dynamic pattern: `allmax`, `oneallmax`, `convmax`, `fcmax`, `convonemax`, `fconemax` |
| `--pill_bias` | `all` | Bias terms that belong to the pill: `all` (every bias term of the model) or `neuron` (only the bias terms of the neurons selected for the pill) |
| `--nworkers` | `50` | Number of FL clients |
| `--nbyz` | `10` | Number of malicious clients |
| `--bias` | `0.5` | Data heterogeneity: `0.1` (IID), `0.5` (Non-IID) |
| `--niter` | `2001` | Number of FL communication rounds |
| `--gpu` | `0` | GPU index |

## Cite Our Work
If you find our work helpful, please consider citing our paper and giving us a star:

```bibtex
@inproceedings{guo2026poisoning,
  title={Poisoning with A Pill: Circumventing Detection in Federated Learning},
  author={Guo, Hanxi and Wang, Hao and Song, Tao and Zheng, Tianhang and Hua, Yang and Guan, Haibing and Zhang, Xiangyu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={26},
  pages={21432--21440},
  year={2026}
}
```
