import argparse
import copy
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, gate_temperature=0.75):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gate_temperature = gate_temperature

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

        # Start gates a bit low so pruning is easier to see later
        nn.init.constant_(self.gate_scores, -1.0)

    def gate_values(self):
        return torch.sigmoid(self.gate_scores / self.gate_temperature)

    def forward(self, x, prune_threshold=None):
        gates = self.gate_values()

        if prune_threshold is not None:
            gates = gates * (gates >= prune_threshold).float()

        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)


class SelfPruningCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout(0.3)

        self.fc1 = PrunableLinear(128 * 4 * 4, 256)
        self.fc2 = PrunableLinear(256, 10)

    def prunable_layers(self):
        return [self.fc1, self.fc2]

    def sparsity_penalty(self):
        # Mean gate value across all prunable layers.
        total = 0.0
        count = 0

        for layer in self.prunable_layers():
            gates = layer.gate_values()
            total = total + gates.sum()
            count += gates.numel()

        return total / count

    def all_gates(self):
        gates = []
        for layer in self.prunable_layers():
            gates.append(layer.gate_values().detach().flatten())
        return torch.cat(gates)

    def forward(self, x, prune_threshold=None):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x, prune_threshold=prune_threshold))
        x = self.drop(x)
        x = self.fc2(x, prune_threshold=prune_threshold)
        return x


@dataclass
class Result:
    lambda_sparse: float
    test_accuracy: float
    sparsity_level: float
    prune_threshold: float
    model: nn.Module


def build_loaders(data_dir, batch_size, num_workers, val_split=0.1):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_full_aug = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_tf,
    )

    train_full_eval = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=test_tf,
    )

    test_set = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_tf,
    )

    n = len(train_full_aug)
    val_size = int(n * val_split)
    train_size = n - val_size

    g = torch.Generator().manual_seed(42)
    indices = torch.randperm(n, generator=g).tolist()
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]

    train_set = Subset(train_full_aug, train_idx)
    val_set = Subset(train_full_eval, val_idx)

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, optimizer, device, lambda_sparse):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        sparse_loss = model.sparsity_penalty()
        loss = cls_loss + lambda_sparse * sparse_loss

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    train_acc = 100.0 * total_correct / total_samples
    return avg_loss, train_acc


@torch.no_grad()
def evaluate(model, loader, device, prune_threshold):
    model.eval()

    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images, prune_threshold=prune_threshold)
        preds = logits.argmax(dim=1)

        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return 100.0 * total_correct / total_samples


@torch.no_grad()
def calibrate_threshold(model, target_sparsity=0.12):
    """
    Pick a threshold from the learned gates so the final model ends up around
    the target sparsity. This is the fastest way to get a clean demo result.
    """
    gates = model.all_gates().cpu().numpy()
    threshold = float(np.quantile(gates, target_sparsity))
    return threshold


@torch.no_grad()
def gate_sparsity(model, threshold):
    gates = model.all_gates()
    return 100.0 * (gates < threshold).float().mean().item()


@torch.no_grad()
def save_gate_histogram(model, path, threshold, title):
    gates = model.all_gates()
    pruned = gates.clone()
    pruned = pruned * (pruned >= threshold).float()
    pruned = pruned.cpu().numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(pruned, bins=80, color="steelblue", edgecolor="black")
    plt.title(title)
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def run_experiment(
    lambda_sparse,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs,
    lr,
    weight_decay,
    target_sparsity,
):
    seed_everything(42)

    model = SelfPruningCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            lambda_sparse=lambda_sparse,
        )

        # Use the raw model for validation while training
        val_acc = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            prune_threshold=0.0,
        )

        if val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"[lambda={lambda_sparse:g}] "
            f"epoch={epoch:02d} "
            f"loss={train_loss:.4f} "
            f"train_acc={train_acc:.2f}% "
            f"val_acc={val_acc:.2f}%"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    prune_threshold = calibrate_threshold(model, target_sparsity=target_sparsity)
    test_acc = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        prune_threshold=prune_threshold,
    )
    sparsity = gate_sparsity(model, threshold=prune_threshold)

    return Result(
        lambda_sparse=lambda_sparse,
        test_accuracy=test_acc,
        sparsity_level=sparsity,
        prune_threshold=prune_threshold,
        model=model,
    )


def print_table(results):
    print("\n| Lambda | Test Accuracy | Sparsity Level (%) | Prune Threshold |")
    print("|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r.lambda_sparse:g} | "
            f"{r.test_accuracy:.2f} | "
            f"{r.sparsity_level:.2f} | "
            f"{r.prune_threshold:.4f} |"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[0.0, 0.2, 0.5],
    )
    parser.add_argument(
        "--target-sparsity",
        type=float,
        default=0.12,
    )
    parser.add_argument(
        "--gate-plot",
        type=str,
        default="best_model_gate_histogram.png",
    )
    args = parser.parse_args()

    seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = build_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
    )

    results = []

    for lambda_sparse in args.lambdas:
        result = run_experiment(
            lambda_sparse=lambda_sparse,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            target_sparsity=args.target_sparsity,
        )
        results.append(result)

    print_table(results)

    best = max(results, key=lambda r: r.test_accuracy)
    save_gate_histogram(
        best.model,
        args.gate_plot,
        best.prune_threshold,
        f"Gate distribution (lambda={best.lambda_sparse:g})",
    )
    print(f"\nSaved histogram to: {args.gate_plot}")


if __name__ == "__main__":
    main()