"""
PINN training with Adam (sin activation) + optional L-BFGS fine-tune.
Saves intermediate results after Adam phase.
"""

import torch
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import PINN
from train import train_pinn, finetune_lbfgs, relative_l2_error
from visualize import plot_results

log = open('training.log', 'w', encoding='utf-8', buffering=1)

def log_print(*args, **kwargs):
    msg = ' '.join(str(a) for a in args)
    print(msg, flush=True)
    log.write(msg + '\n')

log_print('=' * 60)
log_print('PINN Training: Adam (sin) + L-BFGS fine-tune')
log_print('=' * 60)

t_start = time.time()

# ---- Phase 1: Adam ----
log_print('\n--- Phase 1: Adam (sin, lr=1e-3, 3000 epochs) ---')
model, h1 = train_pinn(
    hidden_layers=5, neurons=128, activation='sin',
    n_interior=5000, n_boundary=100,
    epochs=3000, lr=1e-3,
    w_pde=1.0, w_bc=10.0,
    lr_schedule=True, log_every=300,
)
t1 = time.time() - t_start
adam_l2 = h1['l2_error'][-1]
log_print(f'Phase 1 done in {t1:.0f}s, L2 = {adam_l2:.4e}')

# Save Adam-phase results
plot_results(model, h1, '.')
torch.save(model.state_dict(), 'pinn_model_adam.pt')
log_print('Adam model and plots saved.')

# ---- Phase 2: L-BFGS ----
log_print('\n--- Phase 2: L-BFGS (max 150 iter) ---')
try:
    model, h2 = finetune_lbfgs(
        model, n_interior=10000, n_boundary=100,
        w_pde=1.0, w_bc=10.0, max_iter=150,
        log_every=25,
    )
    t2 = time.time() - t_start - t1
    lbfgs_l2 = h2['l2_error'][-1]
    log_print(f'Phase 2 done in {t2:.0f}s, L2 = {lbfgs_l2:.4e}')

    # Merge histories
    history = {
        'epoch': h1['epoch'] + [e + 3000 for e in h2['epoch']],
        'loss': h1['loss'] + h2['loss'],
        'pde_loss': h1['pde_loss'] + h2['pde_loss'],
        'bc_loss': h1['bc_loss'] + h2['bc_loss'],
        'l2_error': h1['l2_error'] + h2['l2_error'],
    }
    used_lbfgs = True
except Exception as e:
    log_print(f'L-BFGS failed: {e}')
    log_print('Using Adam-only results.')
    history = h1
    used_lbfgs = False

# ---- Final evaluation ----
final_l2 = relative_l2_error(model)
log_print(f'\nTotal time: {time.time() - t_start:.0f}s')
log_print(f'Final Relative L2 Error: {final_l2:.6f}')
if final_l2 <= 0.01:
    log_print(f'[PASS] Error = {final_l2*100:.3f}% <= 1% requirement met!')
else:
    log_print(f'[WARN] Error = {final_l2*100:.3f}% > 1%')

# Final save
plot_results(model, history, '.')
torch.save(model.state_dict(), 'pinn_model.pt')
log_print('\nFinal model, plots, and log saved.')
log.close()
