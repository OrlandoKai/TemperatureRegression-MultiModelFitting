import torch



def validate(model, x, y, loss_fn, device=None):
    model.eval()
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    with torch.no_grad():
        pred = model(x)
        mse = loss_fn(pred, y)
        rmse = torch.sqrt(mse)
        mae = torch.mean(torch.abs(pred - y))
        ss_res = torch.sum((pred - y) ** 2)
        ss_tot = torch.sum((y - torch.mean(y)) ** 2)
        r2 = 1.0 if ss_tot.item() == 0 and ss_res.item() == 0 else (0.0 if ss_tot.item() == 0 else 1.0 - ss_res / ss_tot)
    return {
        "mse": mse.item(),
        "rmse": rmse.item(),
        "mae": mae.item(),
        "r2": float(r2.item() if torch.is_tensor(r2) else r2),
    }
