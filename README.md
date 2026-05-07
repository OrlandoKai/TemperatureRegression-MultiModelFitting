# 温度拟合实验增强版

这个项目支持 4 种模型：

- `linear`
- `poly2`
- `poly3`
- `mlp`

## 训练

```powershell
python main.py --model all --epochs 2000 --no-show
```

常用参数：

- `--model linear|poly2|poly3|mlp|all`
- `--epochs`
- `--lr`
- `--hidden-size`
- `--test-ratio`
- `--val-ratio`
- `--patience`
- `--min-delta`
- `--device auto|cpu|cuda`
- `--show-plots` / `--no-show`

训练输出：

- `outputs/<model>/best_model.pth`
- `outputs/<model>/loss_curve.png`
- `outputs/<model>/test_predictions.png`
- `outputs/<model>/residual_analysis.png`
- `outputs/comparisons/fit_overlay.png`
- `outputs/comparisons/loss_comparison.png`
- `outputs/train.log`

## 推理

`--value` 表示输入的华氏温度。

```powershell
python infer.py --model poly3 --value 50
```

也可以直接指定 checkpoint：

```powershell
python infer.py --checkpoint outputs/poly3/best_model.pth --value 50
```

如果不传 `--value`，脚本会交互式提示输入。

