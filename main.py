import argparse
from pathlib import Path

import torch

from config import *
from data.dataset import get_temperature_data
from engine.trainer import train_one_epoch
from engine.validator import validate
from models import (
    LinearRegression,
    PolynomialRegression2,
    PolynomialRegression3,
    TinyMLP,
    available_models,
    build_model,
)
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.logger import setup_logger
from utils.loss import get_loss_fn
from utils.optimizer import get_optimizer
from utils.visualization import (
    plot_fit_overlay,
    plot_loss_comparison,
    plot_loss_curves,
    plot_residual_analysis,
    plot_test_predictions,
)


MODEL_DEFAULT_LRS = {
    "linear": LINEAR_LR,
    "poly2": POLY2_LR,
    "poly3": POLY3_LR,
    "mlp": MLP_LR,
}


def parse_args():
    parser = argparse.ArgumentParser(description="温度拟合实验：线性 / 二次 / 三次 / MLP")
    parser.add_argument("--model", choices=available_models() + ["all"], default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率，默认使用各模型配置")
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE, help="MLP 隐藏层宽度")
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO, help="测试集比例")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="训练集内部验证集比例")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="随机种子")
    parser.add_argument("--normalize-scale", type=float, default=NORMALIZE_SCALE, help="输入缩放系数")
    parser.add_argument("--print-interval", type=int, default=PRINT_INTERVAL, help="打印间隔")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="早停耐心值")
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA, help="验证损失最小改善阈值")
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR, help="结果保存目录")
    parser.add_argument("--device", type=str, default=DEVICE, choices=["auto", "cpu", "cuda"], help="运行设备")
    show_group = parser.add_mutually_exclusive_group()
    show_group.add_argument("--show-plots", dest="show_plots", action="store_true", help="弹窗显示图像")
    show_group.add_argument("--no-show", dest="show_plots", action="store_false", help="不弹窗显示图像")
    parser.set_defaults(show_plots=False)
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


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_train_val(x, y, val_ratio=0.1, seed=42):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 (0, 1) 之间")
    num_samples = x.shape[0]
    val_size = max(1, int(round(num_samples * val_ratio)))
    train_size = num_samples - val_size
    if train_size <= 0:
        raise ValueError("验证集比例过大，导致训练集为空")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(num_samples, generator=generator)
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def get_original_equation(model, model_name, scale):
    if isinstance(model, LinearRegression):
        w = model.linear.weight.item() * scale
        b = model.linear.bias.item()
        return f"t_c = {w:.3f} × u + {b:.3f}"
    if isinstance(model, PolynomialRegression2):
        w2 = model.w2.item() * scale**2
        w1 = model.w1.item() * scale
        b = model.b.item()
        return f"t_c = {w2:.3f} × u² + {w1:.3f} × u + {b:.3f}"
    if isinstance(model, PolynomialRegression3):
        w3 = model.w3.item() * scale**3
        w2 = model.w2.item() * scale**2
        w1 = model.w1.item() * scale
        b = model.b.item()
        return f"t_c = {w3:.3f} × u³ + {w2:.3f} × u² + {w1:.3f} × u + {b:.3f}"
    if isinstance(model, TinyMLP):
        params = sum(p.numel() for p in model.parameters())
        return f"{model_name} 小型神经网络（参数量: {params}，无显式多项式公式）"
    return model_name


def load_model_from_checkpoint(checkpoint_path, device):
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    hidden_size = checkpoint.get("hidden_size", HIDDEN_SIZE)
    model = build_model(model_name, hidden_size=hidden_size).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_experiment(model_name, train_x, train_y, val_x, val_y, test_x, test_y, args, logger, save_root, device):
    seed_everything(args.seed)

    model = build_model(model_name, hidden_size=args.hidden_size).to(device)
    loss_fn = get_loss_fn()
    lr = args.lr if args.lr is not None else MODEL_DEFAULT_LRS[model_name]
    optimizer_name = "sgd" if model_name == "linear" else "adam"
    optimizer = get_optimizer(model, lr, optimizer_name=optimizer_name)

    train_x_scaled = args.normalize_scale * train_x
    val_x_scaled = args.normalize_scale * val_x
    test_x_scaled = args.normalize_scale * test_x

    model_dir = save_root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / CHECKPOINT_NAME

    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    train_losses = []
    val_losses = []

    logger.info("===== 开始训练：%s =====", model_name)
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_x_scaled, train_y, loss_fn, optimizer, device=device)
        val_metrics = validate(model, val_x_scaled, val_y, loss_fn, device=device)

        train_losses.append(train_loss)
        val_losses.append(val_metrics["mse"])

        if val_metrics["mse"] < best_val_loss - args.min_delta:
            best_val_loss = val_metrics["mse"]
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(
                checkpoint_path,
                model,
                {
                    "model_name": model_name,
                    "hidden_size": args.hidden_size,
                    "normalize_scale": args.normalize_scale,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "seed": args.seed,
                },
            )
        else:
            bad_epochs += 1

        if epoch % max(1, args.print_interval) == 0 or epoch == args.epochs - 1:
            logger.info(
                "Epoch %4d | Train Loss: %.4f | Val MSE: %.4f | RMSE: %.4f | MAE: %.4f | R2: %.4f",
                epoch,
                train_loss,
                val_metrics["mse"],
                val_metrics["rmse"],
                val_metrics["mae"],
                val_metrics["r2"],
            )

        if bad_epochs >= args.patience:
            logger.info("Early stopping triggered at epoch %d (best epoch: %d, best val mse: %.4f)", epoch, best_epoch, best_val_loss)
            break

    if checkpoint_path.exists():
        model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    else:
        checkpoint = {
            "model_name": model_name,
            "hidden_size": args.hidden_size,
            "normalize_scale": args.normalize_scale,
        }

    test_metrics = validate(model, test_x_scaled, test_y, loss_fn, device=device)
    with torch.no_grad():
        test_pred = model(test_x_scaled.to(device)).detach().cpu()
        residuals = (test_y.to(device) - model(test_x_scaled.to(device))).detach().cpu()

        grid_min = torch.min(torch.cat([train_x, val_x, test_x])).item()
        grid_max = torch.max(torch.cat([train_x, val_x, test_x])).item()
        curve_x = torch.linspace(grid_min, grid_max, 200).unsqueeze(1)
        curve_y = model((args.normalize_scale * curve_x).to(device)).detach().cpu()

    plot_loss_curves(
        train_losses,
        val_losses,
        title=f"{model_name} 训练/验证损失曲线",
        save_path=model_dir / "loss_curve.png",
        show=args.show_plots,
    )
    plot_test_predictions(
        test_x,
        test_y,
        test_pred,
        model_name=model_name,
        metrics=test_metrics,
        save_path=model_dir / "test_predictions.png",
        show=args.show_plots,
    )
    plot_residual_analysis(
        test_x,
        residuals,
        model_name=model_name,
        metrics=test_metrics,
        save_path=model_dir / "residual_analysis.png",
        show=args.show_plots,
    )

    equation = get_original_equation(model, model_name, args.normalize_scale)
    logger.info("%s 训练完成", model_name)
    logger.info("%s", equation)
    logger.info(
        "测试集结果 | MSE=%.4f | RMSE=%.4f | MAE=%.4f | R2=%.4f",
        test_metrics["mse"],
        test_metrics["rmse"],
        test_metrics["mae"],
        test_metrics["r2"],
    )
    logger.info("最优模型已保存到: %s", checkpoint_path)

    return {
        "model": model_name,
        "equation": equation,
        "metrics": test_metrics,
        "save_dir": str(model_dir),
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "curve_x": curve_x.detach().cpu(),
        "curve_y": curve_y.detach().cpu(),
        "test_x": test_x.detach().cpu(),
        "test_y": test_y.detach().cpu(),
        "test_pred": test_pred.detach().cpu(),
        "residuals": residuals.detach().cpu(),
    }


def main():
    args = parse_args()
    device = select_device(args.device)
    save_root = resolve_save_dir(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(save_root / LOG_NAME)

    seed_everything(args.seed)
    logger.info("使用设备: %s", device)

    train_x, train_y, test_x, test_y = get_temperature_data(
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    train_x, train_y, val_x, val_y = split_train_val(train_x, train_y, val_ratio=args.val_ratio, seed=args.seed)
    logger.info("数据划分完成 | 训练集: %d | 验证集: %d | 测试集: %d", len(train_x), len(val_x), len(test_x))

    model_list = available_models() if args.model == "all" else [args.model]
    results = []
    for model_name in model_list:
        results.append(run_experiment(model_name, train_x, train_y, val_x, val_y, test_x, test_y, args, logger, save_root, device))

    comparison_dir = save_root / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_comparison(
        {item["model"]: item["train_losses"] for item in results},
        title="多模型损失收敛对比",
        save_path=comparison_dir / "loss_comparison.png",
        show=args.show_plots,
    )
    plot_fit_overlay(
        torch.cat([train_x, val_x, test_x], dim=0),
        torch.cat([train_y, val_y, test_y], dim=0),
        [
            {"label": item["model"], "x": item["curve_x"], "y": item["curve_y"]}
            for item in results
        ],
        title="线性 / 二次 / 三次 / MLP 拟合曲线对比",
        save_path=comparison_dir / "fit_overlay.png",
        show=args.show_plots,
    )

    logger.info("===== 实验汇总 =====")
    for item in results:
        metrics = item["metrics"]
        logger.info(
            "%6s | MSE=%.4f | RMSE=%.4f | MAE=%.4f | R2=%.4f | best_epoch=%s | %s",
            item["model"],
            metrics["mse"],
            metrics["rmse"],
            metrics["mae"],
            metrics["r2"],
            item["best_epoch"],
            item["equation"],
        )
    logger.info("对比图已保存到: %s", comparison_dir)


if __name__ == "__main__":
    main()
