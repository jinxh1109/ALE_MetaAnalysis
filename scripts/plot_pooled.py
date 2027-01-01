"""Render the observed masks only. Label slices by MNI y (mm)."""

from pathlib import Path
import numpy as np
import nibabel as nib
from nilearn.datasets import load_mni152_template
from scipy.ndimage import map_coordinates
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import csv

p = Path(__file__).resolve().parents[1] / "results/Pooled_10000"
a, b = [nib.load(p / t / "significant.nii.gz") for t in ("dynamic", "static")]
assert np.allclose(a.affine, b.affine)
bg = load_mni152_template(resolution=1)
T = bg.get_fdata()
T /= T.max()


def slice_at(img, data, y, step):
    x, z = np.meshgrid(np.arange(-90, 91, step), np.arange(-66, 85, step))
    ijk = nib.affines.apply_affine(
        np.linalg.inv(img.affine), np.stack([x, x * 0 + y, z], axis=-1)
    )
    return map_coordinates(data, ijk.transpose(2, 0, 1), order=0), [
        -90 - step / 2,
        90 + step / 2,
        -66 - step / 2,
        84 + step / 2,
    ]


def panels(arr, cuts, colors, labels, title, filename):
    fig, axes = plt.subplots(
        1, len(cuts), figsize=(3.6 * len(cuts), 4.25), squeeze=False
    )
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.02, bottom=0.17, top=0.87)
    fig.suptitle(title, fontsize=14, weight="bold", color="#19374a", y=0.966)
    for ax, y in zip(axes.flat, cuts):
        t, e = slice_at(bg, T, y, 1)
        ax.imshow(
            np.ma.masked_less(t, 0.05),
            origin="lower",
            extent=e,
            cmap="gray",
            vmin=-0.12,
            vmax=1.05,
        )
        v, e = slice_at(a, arr, y, 2)
        ax.imshow(
            np.ma.masked_equal(v, 0),
            origin="lower",
            extent=e,
            cmap=ListedColormap(colors),
            vmin=0.5,
            vmax=len(colors) + 0.5,
            interpolation="nearest",
        )
        ax.axis("off")
        ax.text(0, -68, f"y = {y} mm", ha="center")
        for x, l in [(-85, "L"), (85, "R")]:
            ax.text(x, 10, l, ha="center", weight="bold")
    fig.legend(
        handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
        loc="lower center",
        ncol=len(colors),
        frameon=False,
    )
    fig.savefig(p / (filename + ".png"), dpi=450)
    fig.savefig(p / (filename + ".pdf"), dpi=300)
    plt.close(fig)


panels(
    a.get_fdata() + 2 * b.get_fdata(),
    [-72, -58, -46, -6],
    ["#038aac", "#ee9034", "#752f95"],
    ["Dynamic only", "Static only", "Overlap"],
    "Pooled ALE across SI, BP and FP    /    Descriptive overlap",
    "pooled_overlap",
)
for k in ("contrast", "matched"):
    rows = []
    v = np.zeros(a.shape)
    for j, d in enumerate(["dynamic_gt_static", "static_gt_dynamic"]):
        rows.extend(csv.DictReader((p / k / (d + ".csv")).open(encoding="utf-8-sig")))
        im = nib.load(p / k / (d + ".nii.gz"))
        assert np.allclose(im.affine, a.affine)
        v += (j + 1) * im.get_fdata()
    if rows:
        cuts = sorted({int(float(r["y"])) for r in rows})
        for y in [-70, -48, -6]:
            if len(cuts) < 3 and y not in cuts:
                cuts.append(y)
        panels(
            v,
            sorted(cuts),
            ["#038aac", "#ee9034"],
            ["Dynamic > static", "Static > dynamic"],
            ("Pooled" if k == "contrast" else "Category-matched")
            + " ALE subtraction    /    Cluster FWE p < .05",
            k + "_slices",
        )
