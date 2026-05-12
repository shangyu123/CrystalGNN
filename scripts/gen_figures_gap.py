"""Generate band gap prediction visualization."""
import sys, os, time, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Subset
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.matbench_dataset import MatBenchDataset
from src.models import get_model
from src.utils import compute_metrics

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

dataset = MatBenchDataset(task_name='matbench_mp_gap', preload=False)
sample = dataset[0]
model = get_model('cgcnn', node_dim=sample.x.shape[1], edge_dim=sample.edge_attr.shape[1],
                  hidden_dim=128, num_layers=4, output_dim=1).to(device)
ckpt = torch.load('checkpoints/matbench_mp_gap_cgcnn_best.pt', map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f'Loaded checkpoint from epoch {ckpt.get("epoch", "?")}')

rng = np.random.RandomState(42)
n = len(dataset)
indices = rng.permutation(n)
test_idx = indices[int(n*0.95):]

def collate_fn(b):
    return Batch.from_data_list(b)

test_set = Subset(dataset, test_idx)
test_loader = torch.utils.data.DataLoader(test_set, 128, shuffle=False, collate_fn=collate_fn)

predictions, targets = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
        predictions.extend(out.squeeze(-1).cpu().numpy().flatten())
        targets.extend(batch.y.cpu().numpy().flatten())

predictions = np.array(predictions)
targets = np.array(targets)
m = compute_metrics(targets, predictions)
print(f'Test MAE: {m["MAE"]:.4f}, R²: {m["R2"]:.4f}, RMSE: {m["RMSE"]:.4f}')

os.makedirs('figures', exist_ok=True)

# ── Scatter Plot ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(7, 6))
ax.scatter(targets, predictions, s=3, alpha=0.3, c='#FF5722', edgecolors='none')
lims = [min(targets.min(), predictions.min()) - 0.3,
        max(targets.max(), predictions.max()) + 0.3]
ax.plot(lims, lims, 'k--', linewidth=1.5, alpha=0.7, label='Perfect Prediction')
ax.plot(lims, np.array(lims) + 0.339, 'r:', linewidth=1, alpha=0.5, label='±MAE')
ax.plot(lims, np.array(lims) - 0.339, 'r:', linewidth=1, alpha=0.5)
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel('DFT Band Gap (eV)', fontsize=13)
ax.set_ylabel('CGCNN Prediction (eV)', fontsize=13)
ax.set_title('CGCNN: Predicted vs. DFT Band Gap', fontsize=14, fontweight='bold')
stats_text = f'MAE = {m["MAE"]:.3f} eV\nRMSE = {m["RMSE"]:.3f} eV\n$R^2$ = {m["R2"]:.4f}\nn = {len(targets):,}'
ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.legend(fontsize=10, loc='lower right')
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('figures/scatter_bandgap.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/scatter_bandgap.png')

# ── Error Distribution ────────────────────────────────────────────────────
errors = predictions - targets
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.hist(errors, bins=80, color='#FF5722', alpha=0.7, edgecolor='white', linewidth=0.3)
ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax.axvline(np.percentile(errors, 2.5), color='orange', linestyle=':', linewidth=1, label='95% CI')
ax.axvline(np.percentile(errors, 97.5), color='orange', linestyle=':', linewidth=1)
ax.set_xlabel('Prediction Error (eV)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Band Gap Error Distribution', fontsize=13, fontweight='bold')
err_stats = f'Mean = {np.mean(errors):.4f}\nStd  = {np.std(errors):.4f}\n95% CI = [{np.percentile(errors, 2.5):.3f}, {np.percentile(errors, 97.5):.3f}]'
ax.text(0.97, 0.95, err_stats, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.legend(fontsize=9)

ax = axes[1]
sorted_errors = np.sort(errors)
theoretical = np.linspace(0, 1, len(sorted_errors))
ax.plot(theoretical, sorted_errors, linewidth=1, color='#FF5722')
ax.axhline(0, color='red', linestyle='--', linewidth=0.8)
ax.set_xlabel('Cumulative Probability', fontsize=12)
ax.set_ylabel('Error (eV)', fontsize=12)
ax.set_title('Error Quantile Plot', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/error_bandgap.png', dpi=200, bbox_inches='tight')
plt.close()
print('Saved: figures/error_bandgap.png')

print(f'\nDone! Test set: n={len(targets)}, MAE={m["MAE"]:.4f}, R²={m["R2"]:.4f}')
