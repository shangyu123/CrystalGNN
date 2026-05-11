"""Training: CGCNN on MatBench E_form with on-the-fly graph building.
Uses 50K training samples, 50 epochs. Saves to checkpoints/cgcnn_mp_e_form_50k_epoch50/
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torch_geometric.data import Batch

from src.data.crystal_graph import CrystalGraphBuilder
from src.models import get_model
from src.utils import set_seed, compute_metrics

# ── Settings ──────────────────────────────────────────────────────────────
set_seed(42)
device = torch.device("cuda")
MODEL_NAME = "cgcnn_mp_e_form_50k_epoch50"
N_TRAIN = 50000
N_VAL = 5000
N_TEST = 5000
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
HIDDEN_DIM = 128
NUM_LAYERS = 4

# ── Data ──────────────────────────────────────────────────────────────────
print(f"[{time.strftime('%H:%M:%S')}] Loading MatBench data...", flush=True)
from matminer.datasets import load_dataset
t0 = time.time()
df = load_dataset("matbench_mp_e_form")
target_col = "e_form"
print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(df)} samples in {time.time()-t0:.0f}s", flush=True)

class GraphDataset(Dataset):
    def __init__(self, df, target_col):
        self.df = df.reset_index(drop=True)
        self.target_col = target_col
        self.builder = CrystalGraphBuilder(cutoff=6.0, atom_features="onehot")
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return self.builder.build(row["structure"], target=float(row[target_col]))

def collate(batch): return Batch.from_data_list(batch)

full = GraphDataset(df, target_col)
rng = np.random.RandomState(42)
ix = rng.permutation(len(full))
train_set = Subset(full, ix[:N_TRAIN])
val_set = Subset(full, ix[N_TRAIN:N_TRAIN+N_VAL])
test_set = Subset(full, ix[N_TRAIN+N_VAL:N_TRAIN+N_VAL+N_TEST])

train_loader = torch.utils.data.DataLoader(train_set, BATCH_SIZE, True, collate_fn=collate)
val_loader = torch.utils.data.DataLoader(val_set, BATCH_SIZE, False, collate_fn=collate)
test_loader = torch.utils.data.DataLoader(test_set, BATCH_SIZE, False, collate_fn=collate)
print(f"[{time.strftime('%H:%M:%S')}] Train={N_TRAIN} Val={N_VAL} Test={N_TEST}", flush=True)

# ── Model ─────────────────────────────────────────────────────────────────
sample = full[0]
model = get_model("cgcnn", node_dim=sample.x.shape[1], edge_dim=sample.edge_attr.shape[1],
                  hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = torch.nn.MSELoss()
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
print(f"[{time.strftime('%H:%M:%S')}] Model: {model.num_params:,} params on {torch.cuda.get_device_name(0)}", flush=True)

# ── Training loop ─────────────────────────────────────────────────────────
best_mae = float("inf")
os.makedirs(f"checkpoints/{MODEL_NAME}", exist_ok=True)
LOG_FILE = f"checkpoints/{MODEL_NAME}/training.log"

with open(LOG_FILE, "w") as log:
    log.write(f"Model: {MODEL_NAME}\nParams: {model.num_params:,}\n")
    log.write(f"Train: {N_TRAIN} Val: {N_VAL} Test: {N_TEST}\n")
    log.write(f"{'Epoch':>5} {'TrainLoss':>10} {'ValMAE':>8} {'Time(s)':>8} {'LR':>10}\n")
    log.write("-"*45 + "\n")

for epoch in range(1, EPOCHS+1):
    model.train()
    total_loss = 0
    t0 = time.time()
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
        target = batch.y.unsqueeze(-1).to(device)
        na = batch.num_atoms.float().unsqueeze(-1).to(device)
        loss = criterion(out / na, target / na)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    train_loss = total_loss / N_TRAIN

    # Validation
    model.eval()
    vp, vt = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
            target = batch.y.unsqueeze(-1).to(device)
            na = batch.num_atoms.float().unsqueeze(-1).to(device)
            vp.extend((out / na).cpu().numpy().flatten())
            vt.extend((target / na).cpu().numpy().flatten())
    val_mae = float(np.mean(np.abs(np.array(vt) - np.array(vp))))
    lr = optimizer.param_groups[0]["lr"]
    scheduler.step()

    if val_mae < best_mae:
        best_mae = val_mae
        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "val_mae": val_mae
        }, f"checkpoints/{MODEL_NAME}/best.pt")

    dt = time.time() - t0
    line = f"{epoch:5d} {train_loss:10.5f} {val_mae:8.4f} {dt:8.0f} {lr:10.2e}"
    with open(LOG_FILE, "a") as log: log.write(line + "\n")
    if epoch % 2 == 0 or epoch == 1 or epoch == EPOCHS:
        print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)

# ── Test ──────────────────────────────────────────────────────────────────
ckpt = torch.load(f"checkpoints/{MODEL_NAME}/best.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
tp, tt = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
        target = batch.y.unsqueeze(-1).to(device)
        na = batch.num_atoms.float().unsqueeze(-1).to(device)
        tp.extend((out / na).cpu().numpy().flatten())
        tt.extend((target / na).cpu().numpy().flatten())

m = compute_metrics(np.array(tt), np.array(tp))
results = {
    "model": MODEL_NAME, "best_val_mae": best_mae,
    "test_mae": m["MAE"], "test_rmse": m["RMSE"], "test_r2": m["R2"],
    "train_samples": N_TRAIN, "epochs": EPOCHS, "params": model.num_params
}
with open(f"checkpoints/{MODEL_NAME}/results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*50}", flush=True)
print(f"Final Results:", flush=True)
print(f"  Best Val MAE: {best_mae:.4f} eV/atom", flush=True)
print(f"  Test MAE:     {m['MAE']:.4f} eV/atom", flush=True)
print(f"  Test RMSE:    {m['RMSE']:.4f} eV/atom", flush=True)
print(f"  Test R²:      {m['R2']:.4f}", flush=True)
print(f"Model saved: checkpoints/{MODEL_NAME}/", flush=True)
print(f"{'='*50}", flush=True)
