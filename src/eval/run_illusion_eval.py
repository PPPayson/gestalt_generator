"""Train TIMM linear probes to classify positive and negative illusion images."""

import argparse
import json
import os
import random
import traceback

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import BinaryIllusionDataset, FeatureDataset
from src.eval.run_shape_eval import eval_linear_probe, extract_features, train_linear_probe
from src.utils.eval_utils import get_basic_transform


def make_split(samples, val_fraction, seed):
    # Keep the positive and negative versions of each shape together.
    groups = {}
    for index, (path, label) in enumerate(samples):
        groups.setdefault(path.name, []).append(index)
    filenames = list(groups)
    random.Random(seed).shuffle(filenames)
    n_val = min(len(filenames) - 1, max(1, round(len(filenames) * val_fraction)))
    train_indices = []
    val_indices = []
    for filename in filenames[:n_val]:
        val_indices.extend(groups[filename])
    for filename in filenames[n_val:]:
        train_indices.extend(groups[filename])
    return sorted(train_indices), sorted(val_indices)


def run_linear_probe(args):
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model_name, pretrained=True, num_classes=0, in_chans=1)
    data_config = timm.data.resolve_model_data_config(model)
    transform = get_basic_transform(data_config)
    image_dataset = BinaryIllusionDataset(args.data_root, transform=transform)
    train_indices, val_indices = make_split(image_dataset.samples, args.val_fraction, args.seed)
    image_loader = DataLoader(
        image_dataset, batch_size=args.extract_batch_size, num_workers=args.num_workers,
        pin_memory=device.type == "cuda"
    )
    model = model.to(device)
    features, labels = extract_features(model, image_loader, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dataset = FeatureDataset(features, labels)
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size)
    torch.manual_seed(args.seed)
    linear_model = torch.nn.Linear(features.shape[1], 2).to(device)
    optimizer = torch.optim.AdamW(
        linear_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_epoch = train_linear_probe(
        linear_model, train_loader, val_loader, criterion, optimizer, device, args
    )
    train_acc, _ = eval_linear_probe(linear_model, train_loader, criterion, device)
    val_acc, _ = eval_linear_probe(linear_model, val_loader, criterion, device)
    return {"train": train_acc, "val": val_acc, "best_epoch": best_epoch}


def get_args_parser():
    parser = argparse.ArgumentParser("Binary illusion linear probe")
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
    parser.add_argument("--output_file", default="outs/illusion_probe.json")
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
