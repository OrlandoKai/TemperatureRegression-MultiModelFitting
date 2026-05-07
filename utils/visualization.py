from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


# 中文设置
try:
    matplotlib.rc("font", family="SimSun")
except Exception:
    pass
matplotlib.rcParams["axes.unicode_minus"] = False


def _finalize_figure(save_path=None, show=False):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close()


def _to_1d_numpy(tensor):
    return tensor.detach().cpu().numpy().reshape(-1)


def plot_loss_curve(losses, title="训练损失曲线", save_path=None, show=False):
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    _finalize_figure(save_path, show)


def plot_loss_curves(train_losses, val_losses, title="训练/验证损失曲线", save_path=None, show=False):
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    _finalize_figure(save_path, show)


def plot_fit_result(x, y, model, x_scale, title="模型拟合结果", save_path=None, show=False):
    x_np = x.detach().cpu().numpy().reshape(-1)
    y_np = y.detach().cpu().numpy().reshape(-1)

    x_line = torch.linspace(x.min(), x.max(), 200).unsqueeze(1)
    y_line = model(x_scale * x_line).detach().cpu().numpy().reshape(-1)

    plt.figure(figsize=(10, 5))
    plt.scatter(x_np, y_np, label="真实数据", alpha=0.7)
    plt.plot(x_line.detach().cpu().numpy().reshape(-1), y_line, "r-", linewidth=2, label="拟合曲线")
    plt.title(title)
    plt.xlabel("华氏温度")
    plt.ylabel("摄氏度")
    plt.legend()
    plt.grid(True)
    _finalize_figure(save_path, show)


def plot_test_predictions(test_x, test_y, pred_y, model_name, metrics=None, save_path=None, show=False):
    x_np = _to_1d_numpy(test_x)
    y_true = _to_1d_numpy(test_y)
    y_pred = _to_1d_numpy(pred_y)

    order = x_np.argsort()
    metric_text = ""
    if metrics:
        metric_text = f" | MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}"

    plt.figure(figsize=(10, 5))
    plt.scatter(x_np, y_true, label="测试集真实值", alpha=0.75)
    plt.scatter(x_np, y_pred, label="测试集预测值", marker="x", alpha=0.85)
    plt.plot(x_np[order], y_pred[order], color="crimson", linewidth=1.5, alpha=0.8)
    plt.title(f"{model_name} 测试集预测点图{metric_text}")
    plt.xlabel("华氏温度")
    plt.ylabel("摄氏度")
    plt.legend()
    plt.grid(True)
    _finalize_figure(save_path, show)


def plot_fit_overlay(x, y, curve_results, title="多模型拟合曲线对比", save_path=None, show=False):
    x_np = _to_1d_numpy(x)
    y_np = _to_1d_numpy(y)

    plt.figure(figsize=(10, 5))
    plt.scatter(x_np, y_np, label="真实数据", alpha=0.7, color="black", s=20)

    for item in curve_results:
        curve_x = _to_1d_numpy(item["x"])
        curve_y = _to_1d_numpy(item["y"])
        plt.plot(curve_x, curve_y, linewidth=2, label=item["label"], color=item.get("color"))

    plt.title(title)
    plt.xlabel("华氏温度")
    plt.ylabel("摄氏度")
    plt.legend()
    plt.grid(True)
    _finalize_figure(save_path, show)


def plot_residual_analysis(test_x, residuals, model_name, metrics=None, save_path=None, show=False):
    x_np = _to_1d_numpy(test_x)
    residual_np = _to_1d_numpy(residuals)
    metric_text = ""
    if metrics:
        metric_text = f" | MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].scatter(x_np, residual_np, alpha=0.75, color="tab:blue")
    axes[0].axhline(0.0, color="crimson", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"{model_name} 残差散点图{metric_text}")
    axes[0].set_xlabel("华氏温度")
    axes[0].set_ylabel("残差 = 真实值 - 预测值")
    axes[0].grid(True)

    axes[1].hist(residual_np, bins=15, color="tab:orange", alpha=0.8, edgecolor="white")
    axes[1].axvline(0.0, color="crimson", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"{model_name} 残差直方图")
    axes[1].set_xlabel("残差")
    axes[1].set_ylabel("频数")
    axes[1].grid(True)

    fig.tight_layout()
    _finalize_figure(save_path, show)


def plot_loss_comparison(loss_history_map, title="多模型损失收敛对比", save_path=None, show=False):
    plt.figure(figsize=(10, 5))
    for model_name, losses in loss_history_map.items():
        plt.plot(range(len(losses)), losses, linewidth=2, label=model_name)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.legend()
    plt.grid(True)
    _finalize_figure(save_path, show)

