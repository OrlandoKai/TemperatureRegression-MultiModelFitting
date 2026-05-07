import argparse
from pathlib import Path

import torch

from config import CHECKPOINT_NAME, DEVICE, NORMALIZE_SCALE, SAVE_DIR, HIDDEN_SIZE
from models import build_model, available_models
from utils.checkpoint import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="温度推理：输入华氏温度，输出摄氏度")
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint 路径，默认根据 model 自动定位")
    parser.add_argument("--model", type=str, default="linear", choices=available_models(), help="checkpoint 所属模型")
    parser.add_argument("--value", type=float, default=None, help="华氏温度值")
    parser.add_argument("--device", type=str, default=DEVICE, choices=["auto", "cpu", "cuda"], help="运行设备")
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR, help="结果保存目录")
    return parser.parse_args()


def resolve_save_dir(save_dir):
    save_path = Path(save_dir).expanduser()
    if save_path.is_absolute():
        return save_path
    return Path(__file__).resolve().parent / save_path


def select_device(requested_device):
    requested_device = requested_device.lower()
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested_device)


def resolve_checkpoint_path(args):
    if args.checkpoint:
        return Path(args.checkpoint).expanduser()
    return resolve_save_dir(args.save_dir) / args.model / CHECKPOINT_NAME


def load_model(checkpoint_path, device):
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    hidden_size = checkpoint.get("hidden_size", HIDDEN_SIZE)
    normalize_scale = checkpoint.get("normalize_scale", NORMALIZE_SCALE)
    model = build_model(model_name, hidden_size=hidden_size).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, normalize_scale, checkpoint


def main():
    args = parse_args()
    device = select_device(args.device)
    checkpoint_path = resolve_checkpoint_path(args)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到 checkpoint: {checkpoint_path}")

    value = args.value
    if value is None:
        raw = input("请输入华氏温度: ").strip()
        value = float(raw)

    model, normalize_scale, checkpoint = load_model(checkpoint_path, device)
    x = torch.tensor([[value]], dtype=torch.float32, device=device)
    x_scaled = normalize_scale * x
    with torch.no_grad():
        pred = model(x_scaled).item()

    print(f"checkpoint: {checkpoint_path}")
    print(f"model: {checkpoint['model_name']}")
    print(f"输入华氏温度: {value}")
    print(f"输出: {pred:.1f}℃")


if __name__ == "__main__":
    main()

