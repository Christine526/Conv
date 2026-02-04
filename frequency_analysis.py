# -*- coding: utf-8 -*-
"""
Overlay of anchored Δlog10-PSD curves for three IE tasks in ONE plot.
Reads:
  frequency_analysis_data/
    lowlight.png, lowlight_gt.png
    underwater.png, underwater_gt.png
    super_gt.png               # SR only has GT
Output:
  freq_logratio_anchored_overlay.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 只保存不弹窗
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- IO ----------------
def _read_with_pillow(path):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
    arr /= (65535.0 if arr.max() > 255 else 255.0)
    return arr

def _read_with_imageio(path):
    import imageio.v3 as iio
    arr = iio.imread(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = arr.astype(np.float32)
    arr /= (65535.0 if arr.max() > 255 else 255.0)
    return arr

def read_rgb(path: Path) -> np.ndarray:
    try:
        return _read_with_pillow(path)
    except Exception:
        return _read_with_imageio(path)

def center_crop_to_min(a: np.ndarray, b: np.ndarray):
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    def crop(x):
        y0 = (x.shape[0] - h) // 2
        x0 = (x.shape[1] - w) // 2
        return x[y0:y0+h, x0:x0+w, :]
    return crop(a), crop(b)

# ---------------- color/utility ----------------
def srgb_to_linear(img):
    # 简化的逆gamma，有助于削弱曝光差异
    return np.clip(np.power(np.clip(img, 0, 1), 2.2), 0, 1)

def to_Y(img):
    return 0.299*img[...,0] + 0.587*img[...,1] + 0.114*img[...,2]

def to_chroma_RG_BG(img):
    R, G, B = img[...,0], img[...,1], img[...,2]
    return R - G, B - G  # C1, C2

def hann2d(h, w):
    return (np.hanning(h)[:, None] * np.hanning(w)[None, :]).astype(np.float32)

# ---------------- spectrum ----------------
def radial_psd(img2d, nbins=256, apply_hann=True):
    """径向PSD（线性功率），不做每曲线归一化。"""
    g = img2d.astype(np.float32)
    if apply_hann:
        g = g * hann2d(*g.shape)
    G = np.fft.fft2(g)
    P = np.abs(G)**2
    P = np.fft.fftshift(P)

    h, w = P.shape
    y, x = np.indices((h, w))
    cy, cx = (h-1)/2.0, (w-1)/2.0
    r = np.sqrt((x-cx)**2 + (y-cy)**2)
    r_norm = r / r.max()

    bins = np.linspace(0, 1.0, nbins+1)
    psd = np.zeros(nbins, dtype=np.float64)
    for i in range(nbins):
        m = (r_norm >= bins[i]) & (r_norm < bins[i+1])
        if np.any(m):
            psd[i] = P[m].mean()
    f = 0.5*(bins[:-1] + bins[1:])
    return f, psd

def log_ratio_anchored(f, Pin, Pgt, mid=(0.25, 0.60)):
    """
    Δ(k) = log10 Pin - log10 Pgt，然后减去中频段均值，实现“中频锚定到0”。
    """
    log_in = np.log10(Pin + 1e-12)
    log_gt = np.log10(Pgt + 1e-12)
    d = log_in - log_gt
    m = (f >= mid[0]) & (f < mid[1])
    anchor = d[m].mean() if np.any(m) else 0.0
    return d - anchor

# ---------------- SR 合成退化 ----------------
def gaussian_blur(ch, sigma=1.8):
    h, w = ch.shape
    fy = np.fft.fftfreq(h); fx = np.fft.fftfreq(w)
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    H = np.exp(-2*(np.pi**2)*sigma**2*(FY**2 + FX**2))
    return np.fft.ifft2(np.fft.fft2(ch) * np.fft.fftshift(H)).real

def blur_down_up(img, scale=2, sigma=1.8):
    out = np.stack([gaussian_blur(img[...,c], sigma) for c in range(3)], axis=-1)
    lr  = out[::scale, ::scale, :]
    up  = lr.repeat(scale, 0).repeat(scale, 1)  # 简化上采；需要可换成 cv2.resize(bicubic)
    return np.clip(up, 0, 1)

# ---------------- main ----------------
def main():
    root = Path("frequency_analysis_data")
    # 读图 & 线性化
    ll_in  = srgb_to_linear(read_rgb(root/"lowlight.png"))
    # ll_in  = srgb_to_linear(read_rgb(root/"demo_data"/"lowlight.png"))
    ll_gt  = srgb_to_linear(read_rgb(root/"lowlight_gt.png"))
    uw_in  = srgb_to_linear(read_rgb(root/"underwater.png"))
    # uw_in  = srgb_to_linear(read_rgb(root/"demo_data"/"underwater.png"))
    uw_gt  = srgb_to_linear(read_rgb(root/"underwater_gt.png"))
    sr_hr  = srgb_to_linear(read_rgb(root/"super_gt.png"))

    # 尺寸对齐
    ll_in, ll_gt = center_crop_to_min(ll_in, ll_gt)
    uw_in, uw_gt = center_crop_to_min(uw_in, uw_gt)

    # 低光：Y（Input vs GT）
    f_ll_in, P_ll_in = radial_psd(to_Y(ll_in))
    f_ll_gt, P_ll_gt = radial_psd(to_Y(ll_gt))
    d_lowlight = log_ratio_anchored(f_ll_in, P_ll_in, P_ll_gt)  # Δlog10 (Input−GT)

    # 水下：色度 R−G（Input vs GT）
    C1_in, _ = to_chroma_RG_BG(uw_in)
    C1_gt, _ = to_chroma_RG_BG(uw_gt)
    f_uw_in, P_uw_in = radial_psd(C1_in)
    f_uw_gt, P_uw_gt = radial_psd(C1_gt)
    d_underwater = log_ratio_anchored(f_uw_in, P_uw_in, P_uw_gt)

    # 超分：Y（LR↑ vs HR）
    sr_lr = blur_down_up(sr_hr, scale=2, sigma=1.8)
    sr_hr, sr_lr = center_crop_to_min(sr_hr, sr_lr)
    f_sr_lr, P_sr_lr = radial_psd(to_Y(sr_lr))
    f_sr_hr, P_sr_hr = radial_psd(to_Y(sr_hr))
    d_sr = log_ratio_anchored(f_sr_lr, P_sr_lr, P_sr_hr)  # Δlog10 (LR↑−HR)

    # 为了叠加到同一轴：频率采样基本一致（同 nbins）；取一个作为 x 轴
    f = f_ll_in  # 各 f_* 长度应一致；若不一致，可做插值对齐

    # 统一y轴范围
    all_d = np.hstack([d_lowlight, d_underwater, d_sr])
    ylo, yhi = np.percentile(all_d, [1, 99])  # 稍微鲁棒

    # --------- 画一张图（叠加三曲线 + 背景 Low/Mid/High）---------
    plt.figure(figsize=(9.8, 4.2))
    ax = plt.gca()

    # 背景分带
    ax.axvspan(0.00, 0.25, alpha=0.10)
    ax.axvspan(0.25, 0.60, alpha=0.06)
    ax.axvspan(0.60, 1.00, alpha=0.10)
    ax.axhline(0.0, color='k', lw=1, alpha=0.6)

    # 底部带标签（轴坐标系）
    ax.text(0.125, 0.02, "Low",  ha="center", va="bottom", transform=ax.transAxes)
    ax.text(0.425, 0.02, "Mid",  ha="center", va="bottom", transform=ax.transAxes)
    ax.text(0.80,  0.02, "High", ha="center", va="bottom", transform=ax.transAxes)

    # 三条曲线（不同颜色）
    ax.plot(f, d_lowlight,   lw=2.2, label="Low-Light")          # C0
    ax.plot(f, d_underwater, lw=2.2, label="Underwater")         # C1
    ax.plot(f, d_sr,         lw=2.2, label="Super-Resolution")   # C2

    ax.set_xlim(0, 1.0)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("Normalized spatial frequency")
    ax.set_ylabel("Δlog10 Power Spectral Density (PSD)")
    # ax.set_title("Δlg-PS Anchored at Mid")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, frameon=True)

    plt.tight_layout()
    out = "freq_logratio_anchored_overlay.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)

if __name__ == "__main__":
    main()
