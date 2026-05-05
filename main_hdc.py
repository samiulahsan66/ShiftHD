import time
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from abcde import model_init, BraggNN_RegHD
from util import str2bool, str2tuple, s2ituple  # kept in case you add more args
from dataset import BraggNNDataset


# ---------------------------------------------------------------------
# Small logging helper to resemble original timestamps
# ---------------------------------------------------------------------
def log(msg: str):
    print(f"[{time.time():.3f}] {msg}", flush=True)


# ---------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Bragg peak finding for HEDM (RegHD version).")

    parser.add_argument("-gpus", type=str, default="0", help="list of visible GPUs (ignored, CPU-only RegHD)")
    parser.add_argument("-expName", type=str, default="debug", help="Experiment name")
    parser.add_argument("-lr", type=float, default=3e-4, help="learning rate (unused for RegHD)")
    parser.add_argument("-mbsz", type=int, default=512, help="mini batch size")
    parser.add_argument("-maxep", type=int, default=50, help="max training epochs")

    # fcsz is unused here; keep as raw string to avoid s2ituple parse issues
    parser.add_argument(
        "-fcsz",
        type=str,
        default="16_8_",
        help="(unused in RegHD version; kept for compatibility)",
    )

    # HDF5 dataset paths – adjust defaults to your actual files
    parser.add_argument(
        "-trh5",
        type=str,
        default="train-ds-psz11.h5",
        help="training HDF5 file (with 'patch' and 'ploc' datasets)",
    )
    parser.add_argument(
        "-vah5",
        type=str,
        default="valid-ds-psz11.h5",
        help="validation HDF5 file",
    )

    # RegHD hyperparams (optional CLI)
    parser.add_argument("--hd_D", type=int, default=4096, help="RegHD hyperdimensional dimension D")
    parser.add_argument("--hd_K", type=int, default=32, help="RegHD cluster count K")
    parser.add_argument("--hd_iters", type=int, default=8, help="RegHD inner iterations")
    parser.add_argument("--hd_bs", type=int, default=256, help="RegHD internal batch size")

    args = parser.parse_args()
    return args


# ---------------------------------------------------------------------
# L2 norm stats helper
# ---------------------------------------------------------------------
def l2_stats(errors: np.ndarray):
    """
    errors: array of shape [N] with per-sample L2 norms
    """
    avg = float(errors.mean())
    p50 = float(np.percentile(errors, 50.0))
    p75 = float(np.percentile(errors, 75.0))
    p95 = float(np.percentile(errors, 95.0))
    p995 = float(np.percentile(errors, 99.5))
    return avg, p50, p75, p95, p995


# ---------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------
def main(args):
    torch_devs = torch.device("cpu")  # RegHD implementation is CPU-oriented

    # ---------------- Data loading ----------------
    log("loading data into CPU memory, it will take a while ... ...")

    # BraggNNDataset(ifn): ifn is HDF5 filename with 'patch' and 'ploc'
    trset = BraggNNDataset(args.trh5)
    vaset = BraggNNDataset(args.vah5)

    tr_loader = DataLoader(trset, batch_size=args.mbsz, shuffle=True, num_workers=4, pin_memory=False)
    va_loader = DataLoader(vaset, batch_size=args.mbsz, shuffle=False, num_workers=4, pin_memory=False)

    log(f"loaded training set with {len(trset)} samples, and validation set with {len(vaset)} samples ")

    # Deduce image size from one sample
    sample_x, sample_y = trset[0]
    # sample_x is expected [H, W] or [1, H, W]
    if sample_x.dim() == 3:
        _, H, W = sample_x.shape
    elif sample_x.dim() == 2:
        H, W = sample_x.shape
    else:
        raise RuntimeError(f"Unexpected sample_x shape: {sample_x.shape}")
    assert H == W, f"Expected square patches, got {H}x{W}"
    imgsz = H

    # ---------------- Model / criterion ----------------
    model = BraggNN_RegHD(
        imgsz=imgsz,
        D=args.hd_D,
        K=args.hd_K,
        iters=args.hd_iters,
        batch_size=args.hd_bs,
    )

    criterion = torch.nn.MSELoss()

    # ---------------- Training loop (HD-style) ----------------
    for ep in range(args.maxep):
        ep_start = time.time()

        # 1) Train RegHD using its own update rule on the full training set
        model.fit_from_loader(tr_loader, device=torch.device("cpu"))

        # 2) Evaluate on training set
        model.eval()
        train_losses = []
        train_l2 = []

        with torch.no_grad():
            for x_mb, y_mb in tr_loader:
                x_mb = x_mb.to(torch_devs)
                y_mb = y_mb.to(torch_devs)  # [B, 2]

                pred = model(x_mb)  # [B, 2]
                loss = criterion(pred, y_mb)
                train_losses.append(loss.item())

                # per-sample L2 error
                err = (pred - y_mb).norm(dim=1)  # [B]
                train_l2.append(err.cpu().numpy())

        train_losses = np.array(train_losses, dtype=np.float64)
        train_l2 = np.concatenate(train_l2, axis=0)

        # 3) Evaluate on validation set
        val_losses = []
        val_l2 = []

        with torch.no_grad():
            for x_mb, y_mb in va_loader:
                x_mb = x_mb.to(torch_devs)
                y_mb = y_mb.to(torch_devs)

                pred = model(x_mb)
                loss = criterion(pred, y_mb)
                val_losses.append(loss.item())

                err = (pred - y_mb).norm(dim=1)
                val_l2.append(err.cpu().numpy())

        val_losses = np.array(val_losses, dtype=np.float64)
        val_l2 = np.concatenate(val_l2, axis=0)

        # 4) Aggregate stats
        train_loss_mean = float(train_losses.mean())
        val_loss_mean = float(val_losses.mean())

        ep_time = (time.time() - ep_start) * 1000.0  # ms

        tr_avg, tr_p50, tr_p75, tr_p95, tr_p995 = l2_stats(train_l2)
        va_avg, va_p50, va_p75, va_p95, va_p995 = l2_stats(val_l2)

        # ---------------- Logging (similar style to original) ----------------
        log(
            f"Epoch: {ep:05d}, loss: {val_loss_mean:.4f}, "
            f"elapse: {ep_time:.2f}ms/epoch"
        )

        print(
            f"[Train] @ {ep:05d} l2-norm of {len(train_l2):6d} samples: "
            f"Avg.: {tr_avg:.4f}, 50th: {tr_p50:.3f}, 75th: {tr_p75:.3f}, "
            f"95th: {tr_p95:.3f}, 99.5th: {tr_p995:.3f} (pixels).",
            flush=True,
        )

        print(
            f"[Valid] @ {ep:05d} l2-norm of {len(val_l2):6d} samples: "
            f"Avg.: {va_avg:.4f}, 50th: {va_p50:.3f}, 75th: {va_p75:.3f}, "
            f"95th: {va_p95:.3f}, 99.5th: {va_p995:.3f} (pixels) ",
            flush=True,
        )


if __name__ == "__main__":
    args = get_args()
    main(args)
