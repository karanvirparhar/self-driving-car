"""Export a trained DrivingCNN checkpoint to ONNX format."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from .model import DrivingCNN


class OnnxExportModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features[:8]
        self.head = model.head

    def forward(self, image):
        features = self.features(image)
        height, width = features.shape[-2:]
        pooled_rows = []
        for row in range(2):
            row_start = row * height // 2
            row_end = ((row + 1) * height + 1) // 2
            pooled_columns = []
            for column in range(4):
                column_start = column * width // 4
                column_end = ((column + 1) * width + 3) // 4
                region = features[
                    :, :, row_start:row_end, column_start:column_end
                ].mean(dim=(2, 3), keepdim=True)
                pooled_columns.append(region)
            pooled_rows.append(torch.cat(pooled_columns, dim=3))
        pooled = torch.cat(pooled_rows, dim=2).flatten(1)
        return self.head(pooled)


def export_checkpoint(checkpoint_path, output_path):
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = DrivingCNN()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_size = checkpoint.get("image_size", [120, 160])
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(not isinstance(size, int) or size <= 0 for size in image_size)
    ):
        raise ValueError("Checkpoint image_size must be [height, width] with positive integers.")
    normalization = checkpoint.get(
        "normalization",
        {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    )
    mean = normalization.get("mean", [])
    std = normalization.get("std", [])
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(float(value)) for value in mean + std)
        or any(float(value) <= 0 for value in std)
    ):
        raise ValueError("Checkpoint normalization must contain three means and positive standard deviations.")
    outputs = checkpoint.get("outputs", ["steering", "throttle"])
    if outputs != ["steering", "throttle"]:
        raise ValueError("Checkpoint outputs must be ordered as ['steering', 'throttle'].")

    height, width = image_size
    sample = torch.zeros((1, 3, height, width), dtype=torch.float32)
    export_model = OnnxExportModel(model).eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        sample,
        output_path,
        input_names=["image"],
        output_names=["controls"],
        opset_version=17,
        dynamo=False,
    )

    import onnx

    onnx.checker.check_model(onnx.load(output_path))
    metadata = {
        "image_size": [height, width],
        "normalization": {"mean": mean, "std": std},
        "outputs": outputs,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Exported and checked {output_path}")
    print(f"Input size: {height}x{width}; outputs: {metadata['outputs']}")


def main():
    parser = argparse.ArgumentParser(description="Export a trained PyTorch driving model to ONNX.")
    parser.add_argument("--model", default="models/lane-following-model.pt")
    parser.add_argument("--output", default="models/lane-following-model.onnx")
    args = parser.parse_args()
    export_checkpoint(args.model, args.output)


if __name__ == "__main__":
    main()
