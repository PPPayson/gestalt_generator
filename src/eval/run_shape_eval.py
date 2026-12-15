"""Train vertex-count probes on controls and evaluate held-out positive images."""

import argparse
import copy
import json
import os
import traceback

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.dataset import FeatureDataset, VertexDataset
from src.utils.eval_utils import get_basic_transform


def make_split(labels, val_fraction, seed):
    generator = torch.Generator().manual_seed(seed)
    train_indices = []
    val_indices = []
    for label in torch.unique(labels):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        n_val = min(len(indices) - 1, max(1, round(len(indices) * val_fraction)))
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    return sorted(train_indices), sorted(val_indices)


@torch.no_grad()
def extract_features(model, data_loader, device):
    model.eval()
    features = []
    labels_list = []
    for images, labels in tqdm(data_loader, desc="Extracting features"):
        features.append(model(images.to(device)).cpu())
        labels_list.append(labels)
    return torch.cat(features), torch.cat(labels_list)


@torch.no_grad()
def eval_linear_probe(model, data_loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    for features, labels in data_loader:
        features = features.to(device)
        labels = labels.to(device)
        predictions = model(features)
        loss = criterion(predictions, labels)
        correct += (predictions.argmax(dim=1) == labels).sum().item()
        total += len(labels)
        total_loss += loss.item() * len(labels)
    return 100.0 * correct / total, total_loss / total


def train_linear_probe(model, train_loader, val_loader, criterion, optimizer, device, args):
    best_val_acc = -1.0
    best_state = None
    best_epoch = None
    for epoch in tqdm(range(1, args.epochs + 1), desc="Training probe"):
        model.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            predictions = model(features)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()

        val_acc, _ = eval_linear_probe(model, val_loader, criterion, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    model.load_state_dict(best_state)
    return best_epoch


def run_linear_probe(args):
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model_name, pretrained=True, num_classes=0, in_chans=1)
    data_config = timm.data.resolve_model_data_config(model)
    transform = get_basic_transform(data_config)
    control = VertexDataset(args.data_root, condition="control", transform=transform)
    positive = VertexDataset(args.data_root, condition="positive", transform=transform)
    control_loader = DataLoader(
        control, batch_size=args.extract_batch_size, num_workers=args.num_workers,
        pin_memory=device.type == "cuda"
    )
    model = model.to(device)
    features, vertex_counts = extract_features(model, control_loader, device)
    classes, labels = torch.unique(vertex_counts, sorted=True, return_inverse=True)
    train_indices, val_indices = make_split(labels, args.val_fraction, args.seed)

    # The same indices select paired control and positive images by filename.
    positive_loader = DataLoader(
        Subset(positive, val_indices), batch_size=args.extract_batch_size,
        num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )
    positive_features, positive_counts = extract_features(model, positive_loader, device)
    positive_labels = torch.searchsorted(classes, positive_counts)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dataset = FeatureDataset(features, labels)
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size)
    test_loader = DataLoader(
        FeatureDataset(positive_features, positive_labels), batch_size=args.batch_size
    )
    torch.manual_seed(args.seed)
    linear_model = torch.nn.Linear(features.shape[1], len(classes)).to(device)
    optimizer = torch.optim.AdamW(
        linear_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_epoch = train_linear_probe(
        linear_model, train_loader, val_loader, criterion, optimizer, device, args
    )
    train_acc, _ = eval_linear_probe(linear_model, train_loader, criterion, device)
    val_acc, _ = eval_linear_probe(linear_model, val_loader, criterion, device)
    test_acc, _ = eval_linear_probe(linear_model, test_loader, criterion, device)
    return {"train": train_acc, "val": val_acc, "test": test_acc, "best_epoch": best_epoch}


def get_args_parser():
    parser = argparse.ArgumentParser("Vertex-count linear probe")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--model_names", nargs="+")
    parser.add_argument("--models_csv", default="assets/results-imagenet.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--extract_batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--reverse_order", action="store_true")
    parser.add_argument("--output_file", default="outs/shape_probe.json")
    return parser


def main():
    args = get_args_parser().parse_args()
    if os.path.exists(args.output_file):
        with open(args.output_file, encoding="utf-8") as file:
            output_dict = json.load(file)
    else:
        output_dict = {}
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    if args.model_names:
        model_names = args.model_names
    else:
        model_names = pd.read_csv(args.models_csv)["model"].tolist()
    if args.reverse_order:
        model_names.reverse()

    for model_name in model_names:
        if model_name in output_dict and output_dict[model_name] != "Failed":
            continue
        print(model_name, flush=True)
        args.model_name = model_name
        try:
            output_dict[model_name] = run_linear_probe(args)
            print(output_dict[model_name], flush=True)
        except Exception as error:
            print(f"Failed for {model_name}: {error}")
            traceback.print_exc()
            output_dict[model_name] = "Failed"
        finally:
            with open(args.output_file, "w", encoding="utf-8") as file:
                json.dump(output_dict, file, indent=4)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
