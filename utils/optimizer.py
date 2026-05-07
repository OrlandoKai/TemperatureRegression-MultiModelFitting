import torch

def get_optimizer(model, lr, optimizer_name="adam"):
    optimizer_name = optimizer_name.lower()
    if optimizer_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr)
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    raise ValueError(f"未知优化器类型: {optimizer_name}")
