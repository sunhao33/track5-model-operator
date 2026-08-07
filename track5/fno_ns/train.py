"""
FNO-NS training loop — supervised vorticity prediction.

Relative L2 loss, learning rate scheduling, checkpointing.
"""

import torch
import torch.nn as nn
import time


def relative_l2(pred, target):
    """‖pred - target‖₂ / ‖target‖₂"""
    return (pred - target).norm() / target.norm()


def train_epoch(model, loader, optimizer, device):
    """Single training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = relative_l2(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def evaluate(model, x_val, y_val, device, batch_size: int = 16):
    """Evaluate relative L2 error on validation set."""
    model.eval()
    n = len(x_val)
    total_error = 0.0

    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = x_val[i:i + batch_size].to(device)
            yb = y_val[i:i + batch_size].to(device)
            pred = model(xb)
            total_error += relative_l2(pred, yb).item() * len(xb)

    return total_error / n


def train(model, train_x, train_y, val_x, val_y,
          epochs: int = 50, batch_size: int = 16, lr: float = 1e-3,
          device: str = 'cpu', log_interval: int = 10):
    """Full training loop with Adam + StepLR scheduler.

    Returns:
        model, history (list of (epoch, train_loss, val_error))
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    from data import NSDataLoader as Loader
    train_loader = Loader(train_x, train_y, batch_size=batch_size, shuffle=True)

    history = []
    best_val = float('inf')
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_error = evaluate(model, val_x, val_y, device, batch_size)
        scheduler.step()
        history.append((epoch, train_loss, val_error))

        if val_error < best_val:
            best_val = val_error
            torch.save(model.state_dict(), 'fno_ns_best.pt')

        if epoch % log_interval == 0 or epoch == 1:
            elapsed = time.perf_counter() - t_start
            print(f"  epoch {epoch:3d}/{epochs} | "
                  f"train_loss={train_loss:.4e} | val_L2={val_error:.4e} | "
                  f"lr={scheduler.get_last_lr()[0]:.1e} | {elapsed:.1f}s")

    print(f"\n  Best val L2: {best_val:.4e}")
    return model, history
