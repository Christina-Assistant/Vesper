import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn


class VesperMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def load_csv(path: Path, target: str):
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or target not in reader.fieldnames:
            raise ValueError(f"CSV must contain target column: {target}")

        feature_names = [name for name in reader.fieldnames if name != target]
        rows = list(reader)

    features = np.asarray(
        [[float(row[name]) for name in feature_names] for row in rows],
        dtype=np.float32,
    )
    targets = np.asarray(
        [float(row[target]) for row in rows],
        dtype=np.float32,
    ).reshape(-1, 1)

    if features.size == 0:
        raise ValueError("Training CSV contains no data rows")

    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0)
    feature_std[feature_std == 0] = 1.0
    features = (features - feature_mean) / feature_std

    return features, targets, feature_names, feature_mean, feature_std


def parse_args():
    parser = argparse.ArgumentParser(description="Train Vesper with PyTorch")
    parser.add_argument("--data", required=True, type=Path, help="CSV training data")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/vesper"))
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    features, targets, feature_names, feature_mean, feature_std = load_csv(
        args.data, args.target
    )

    indices = np.arange(features.shape[0])
    np.random.shuffle(indices)
    features = features[indices]
    targets = targets[indices]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VesperMLP(features.shape[1], args.hidden, 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()

    feature_tensor = torch.from_numpy(features)
    target_tensor = torch.from_numpy(targets)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for start in range(0, features.shape[0], args.batch_size):
            batch_features = feature_tensor[start:start + args.batch_size].to(device)
            batch_targets = target_tensor[start:start + args.batch_size].to(device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_features)
            loss = loss_fn(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_features.shape[0]

        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0:
            mean_loss = total_loss / features.shape[0]
            print(f"epoch={epoch}/{args.epochs} loss={mean_loss:.6f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    save_file(state_dict, f"{args.output}.safetensors")

    metadata = {
        "model": "VesperMLP",
        "architecture": {
            "input_dim": features.shape[1],
            "hidden_dim": args.hidden,
            "output_dim": 1,
        },
        "target": args.target,
        "feature_names": feature_names,
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "weight_format": "safetensors",
    }
    Path(f"{args.output}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"weights={args.output}.safetensors")
    print(f"metadata={args.output}.json")
    print(f"device={device}")


if __name__ == "__main__":
    main()
