import torch


def train_one_epoch(model, x, y, loss_fn, optimizer, device=None):
    model.train()
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    optimizer.zero_grad()

    pred = model(x)
    loss = loss_fn(pred, y)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()

    return loss.item()