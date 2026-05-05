# make_fig4.py
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import BraggNN, model_init
from dataset import BraggNNDataset

psz   = 11                # must match your training
fcsz  = (16, 8, 4, 2)     # must match your training
ckpt  = "debug-itrOut/mdl-it00008.pth"   # pick a checkpoint
mbsz  = 1024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load model
model = BraggNN(imgsz=psz, fcsz=fcsz)
state = torch.load(ckpt, map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

# 2. Load the validation set (same as in main.py)
ds_valid = BraggNNDataset(psz=psz, rnd_shift=0, use='validation')
dl_valid = DataLoader(ds_valid, batch_size=mbsz, shuffle=False,
                      num_workers=8, prefetch_factor=mbsz,
                      drop_last=False, pin_memory=True)

# 3. Run inference and collect predictions, labels, and patches
all_pred = []
all_true = []
all_patches = []

with torch.no_grad():
    for X_mb, y_mb in dl_valid:
        X_mb = X_mb.to(device)
        pred = model(X_mb)
        all_pred.append(pred.cpu().numpy())
        all_true.append(y_mb.numpy())
        all_patches.append(X_mb.cpu().numpy())

pred   = np.concatenate(all_pred, axis=0)   # [N, 2] normalized coords
true   = np.concatenate(all_true, axis=0)   # [N, 2] normalized coords
patches = np.concatenate(all_patches, axis=0)  # [N, 1, psz, psz] or [N, psz, psz]

# 4. Convert to pixel coordinates
true_pix = true * psz
pred_pix = pred * psz

dx = pred_pix[:, 0] - true_pix[:, 0]
dy = pred_pix[:, 1] - true_pix[:, 1]
dist = np.sqrt(dx**2 + dy**2)    # for Fig 4(c)

# 5. Maxima baseline for Fig 4(d)
P = patches
if P.ndim == 4:      # [N, 1, psz, psz]
    P = P[:, 0, :, :]

N = P.shape[0]
flat_idx = P.reshape(N, -1).argmax(axis=1)
max_row = flat_idx // psz
max_col = flat_idx % psz
max_pix = np.stack([max_col, max_row], axis=1).astype(np.float32)

dx_max = max_pix[:, 0] - true_pix[:, 0]
dy_max = max_pix[:, 1] - true_pix[:, 1]
dist_max = np.sqrt(dx_max**2 + dy_max**2)

# Save to disk so you can re-plot without re-running inference
np.savez("fig4_data.npz", dx=dx, dy=dy, dist=dist, dx_max=dx_max, dy_max=dy_max, dist_max=dist_max)
print("Saved fig4_data.npz with", N, "peaks")
