"""Tiled inference with Hann-window blending."""
import numpy as np
import torch


def _make_blend_window(size):
    t = np.linspace(0, np.pi, size, endpoint=False)
    w = np.sin(t) ** 2
    return np.outer(w, w).astype(np.float32)


@torch.no_grad()
def predict_full_raster(model, features, patch_size, stride, device):
    """Tiled inference with Hann-window blending.

    features: (H, W, C). Returns {"embedding": (H, W, D), "seed": (H, W)}.
    """
    model.eval()
    H, W, C = features.shape
    half = patch_size // 2
    pad = patch_size + half
    padded = np.pad(features, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    D = model(torch.zeros(1, C, patch_size, patch_size, device=device))["embedding"].shape[1]

    emb_sum = np.zeros((H, W, D), dtype=np.float32)
    seed_sum = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    win = _make_blend_window(patch_size)

    rows = list(range(pad - half, pad + H, stride))
    cols = list(range(pad - half, pad + W, stride))
    total = len(rows) * len(cols)
    done = 0

    for r in rows:
        for c in cols:
            patch = padded[r:r + patch_size, c:c + patch_size]
            x = torch.from_numpy(patch.transpose(2, 0, 1)[None]).float().to(device)
            preds = model(x)
            emb = preds["embedding"][0].permute(1, 2, 0).cpu().numpy()
            sd = torch.sigmoid(preds["seed"][0, 0]).cpu().numpy()

            oy, ox = r - pad, c - pad
            sr, sc = max(0, -oy), max(0, -ox)
            dr, dc = max(0, oy), max(0, ox)
            ph = min(patch_size - sr, H - dr)
            pw = min(patch_size - sc, W - dc)
            wp = win[sr:sr + ph, sc:sc + pw]

            emb_sum[dr:dr + ph, dc:dc + pw] += emb[sr:sr + ph, sc:sc + pw] * wp[:, :, None]
            seed_sum[dr:dr + ph, dc:dc + pw] += sd[sr:sr + ph, sc:sc + pw] * wp
            wsum[dr:dr + ph, dc:dc + pw] += wp

            done += 1
            if done % 50 == 0 or done == total:
                print(f"Inference: {done}/{total} patches", flush=True)

    emb_out = emb_sum / wsum[:, :, None]
    norms = np.linalg.norm(emb_out, axis=2, keepdims=True)
    return {"embedding": emb_out / norms, "seed": seed_sum / wsum}
