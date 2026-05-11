"""Generate publication-quality visualizations for CrystalGNN results."""
import sys, os, time, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Subset
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.matbench_dataset import MatBenchDataset, get_dataloader
from src.models import get_model
from src.utils import compute_metrics

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

# Load dataset (quick, without preload)
dataset = MatBenchDataset(task_name='matbench_mp_e_form', preload=False)

# Build model with same config as training
sample = dataset[0]
model = get_model('cgcnn', node_dim=sample.x.shape[1], edge_dim=sample.edge_attr.shape[1],
                  hidden_dim=128, num_layers=4, output_dim=1).to(device)

# Load best checkpoint
ckpt_path = 'checkpoints/matbench_mp_e_form_cgcnn_best.pt'
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f'Loaded checkpoint from epoch {ckpt.get("epoch", "?")}')

# Load test set (last 5% of data)
rng = np.random.RandomState(42)
n = len(dataset)
indices = rng.permutation(n)
test_idx = indices[int(n*0.95):]

def collate_fn(batch):
    return Batch.from_data_list(batch)

test_set = Subset(dataset, test_idx)
test_loader = torch.utils.data.DataLoader(test_set, 128, shuffle=False, collate_fn=collate_fn)

# Run predictions
predictions, targets = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
        target = batch.y.unsqueeze(-1).to(device)
        if "e_form" in "matbench_mp_e_form":
            na = batch.num_atoms.float().unsqueeze(-1).to(device)
            predictions.extend((out.squeeze(-1) / na.squeeze(-1)).cpu().numpy().flatten())
            targets.extend((target.squeeze(-1) / na.squeeze(-1)).cpu().numpy().flatten())
        else:
            predictions.extend(out.squeeze(-1).cpu().numpy().flatten())
            targets.extend(target.squeeze(-1).cpu().numpy().flatten())

predictions = np.array(predictions)
targets = np.array(targets)

# Metrics
m = compute_metrics(targets, predictions)
print(f'Test MAE: {m["MAE"]:.4f}, R²: {m["R2"]:.4f}, RMSE: {m["RMSE"]:.4f}')

os.makedirs('figures', exist_ok=True)

# ── 1. Scatter Plot: Predicted vs Actual ─────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(7, 6))
ax.scatter(targets, predictions, s=3, alpha=0.3, c='#2196F3', edgecolors='none')

# Perfect prediction line
lims = [min(targets.min(), predictions.min()) - 0.2,
        max(targets.max(), predictions.max()) + 0.2]
ax.plot(lims, lims, 'k--', linewidth=1.5, alpha=0.7, label='Perfect Prediction')

# ±0.1 eV band
ax.fill_between(lims, np.array(lims)-0.1, np.array(lims)+0.1,
                alpha=0.1, color='gray', label='±0.1 eV band')

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel('DFT Formation Energy (eV/atom)', fontsize=13)
ax.set_ylabel('CGCNN Prediction (eV/atom)', fontsize=13)
ax.set_title('CGCNN: Predicted vs. DFT Formation Energy', fontsize=14, fontweight='bold')

stats_text = f'MAE = {m["MAE"]:.4f} eV/atom\nRMSE = {m["RMSE"]:.4f} eV/atom\n$R^2$ = {m["R2"]:.4f}\nn = {len(targets):,}'
ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.legend(fontsize=10, loc='lower right')
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('figures/scatter_pred_vs_actual.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/scatter_pred_vs_actual.png')

# ── 2. Error Distribution ────────────────────────────────────────────────
errors = predictions - targets
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Histogram
ax = axes[0]
ax.hist(errors, bins=80, color='#4CAF50', alpha=0.7, edgecolor='white', linewidth=0.3)
ax.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Error')
ax.axvline(np.percentile(errors, 2.5), color='orange', linestyle=':', linewidth=1, label='95% CI')
ax.axvline(np.percentile(errors, 97.5), color='orange', linestyle=':', linewidth=1)
ax.set_xlabel('Prediction Error (eV/atom)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Error Distribution', fontsize=13, fontweight='bold')
err_stats = f'Mean = {np.mean(errors):.4f}\nStd  = {np.std(errors):.4f}\n95% CI = [{np.percentile(errors, 2.5):.3f}, {np.percentile(errors, 97.5):.3f}]'
ax.text(0.97, 0.95, err_stats, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.legend(fontsize=9)

# Q-Q plot
ax = axes[1]
sorted_errors = np.sort(errors)
theoretical = np.linspace(0, 1, len(sorted_errors))
ax.plot(theoretical, sorted_errors, linewidth=1, color='#2196F3')
ax.axhline(0, color='red', linestyle='--', linewidth=0.8)
ax.set_xlabel('Cumulative Probability', fontsize=12)
ax.set_ylabel('Error (eV/atom)', fontsize=12)
ax.set_title('Error Quantile Plot', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/error_distribution.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/error_distribution.png')

# ── 3. Learning Curve (from known data points) ──────────────────────────
# Epochs where best models were saved
epoch_data = [
    (1, 0.0532, 0.0393, 0.1693, 0.4909),
    (5, 0.0368, 0.0304, 0.6360, 0.6590),
    (10, 0.0343, 0.0303, 0.6843, 0.7287),
    (11, 0.0327, 0.0286, 0.7186, 0.6737),
    (12, 0.0330, 0.0255, 0.7182, 0.7429),
    (21, 0.0307, 0.0255, 0.7525, 0.7295),
    (29, 0.0282, 0.0235, 0.7928, 0.7941),
    (32, 0.0270, 0.0218, 0.8086, 0.7945),
    (41, 0.0246, 0.0195, 0.8440, 0.8322),
    (47, 0.0232, 0.0183, 0.8647, 0.8472),
    (50, 0.0229, 0.0185, 0.8696, 0.8417),
]
epochs = [e[0] for e in epoch_data]
train_mae = [e[1] for e in epoch_data]
val_mae = [e[2] for e in epoch_data]
train_r2 = [e[3] for e in epoch_data]
val_r2 = [e[4] for e in epoch_data]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# MAE curve
ax = axes[0]
ax.plot(epochs, train_mae, 'o-', color='#2196F3', linewidth=2, markersize=6, label='Train MAE')
ax.plot(epochs, val_mae, 's-', color='#FF5722', linewidth=2, markersize=6, label='Validation MAE')
ax.axhline(y=0.039, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='CGCNN Paper (0.039)')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('MAE (eV/atom)', fontsize=12)
ax.set_title('Learning Curve: MAE', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 52)

# R² curve
ax = axes[1]
ax.plot(epochs, train_r2, 'o-', color='#2196F3', linewidth=2, markersize=6, label='Train R²')
ax.plot(epochs, val_r2, 's-', color='#FF5722', linewidth=2, markersize=6, label='Validation R²')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('R² Score', fontsize=12)
ax.set_title('Learning Curve: R²', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 52)

plt.tight_layout()
plt.savefig('figures/learning_curves.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/learning_curves.png')

# ── 4. Performance comparison bar chart ──────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
models = ['CGCNN (Paper)', 'CrystalGNN\n(Epoch 1)', 'CrystalGNN\n(Epoch 10)', 'CrystalGNN\n(Epoch 32)', 'CrystalGNN\n(Epoch 47)']
maes = [0.039, 0.0393, 0.0303, 0.0218, 0.0183]
colors = ['#BDBDBD', '#64B5F6', '#42A5F5', '#1E88E5', '#0D47A1']
bars = ax.bar(models, maes, color=colors, width=0.6, edgecolor='white', linewidth=0.5)
for bar, mae in zip(bars, maes):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{mae:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_ylabel('MAE (eV/atom)', fontsize=12)
ax.set_title('CGCNN Performance: Paper vs. CrystalGNN', fontsize=13, fontweight='bold')
ax.set_ylim(0, 0.05)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/performance_comparison.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/performance_comparison.png')

print('\nAll visualizations generated in figures/')
print(f'Test set: n={len(targets)}, MAE={m["MAE"]:.4f}, R²={m["R2"]:.4f}')
