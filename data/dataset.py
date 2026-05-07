from pathlib import Path

import torch
import pandas as pd


def get_temperature_data(test_ratio=0.2, seed=42, shuffle=True):
    """读取温度数据，并按比例划分训练集 / 测试集。"""
    csv_path = Path(__file__).resolve().parent / "temperature_data.csv"
    df = pd.read_csv(str(csv_path))

    t_c = torch.tensor(df["t_c"].values, dtype=torch.float32).unsqueeze(1)
    t_u = torch.tensor(df["t_u"].values, dtype=torch.float32).unsqueeze(1)

    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio 必须在 (0, 1) 之间")

    num_samples = t_u.shape[0]
    indices = torch.arange(num_samples)

    if shuffle:
        generator = torch.Generator().manual_seed(seed)
        indices = indices[torch.randperm(num_samples, generator=generator)]

    test_size = max(1, int(round(num_samples * test_ratio)))
    train_size = num_samples - test_size
    if train_size <= 0:
        raise ValueError("测试集比例过大，导致训练集为空")

    train_idx = indices[:train_size]
    test_idx = indices[train_size:]

    return t_u[train_idx], t_c[train_idx], t_u[test_idx], t_c[test_idx]
