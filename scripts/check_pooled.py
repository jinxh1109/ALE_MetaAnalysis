"""Check outputs and write a compact summary from actual maps and tables."""

from pathlib import Path
import json, csv
import nibabel as nib
import numpy as np
from scipy.ndimage import label

root = Path(__file__).resolve().parents[1]
out = root / "results/Pooled_10000"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


counts = {r["group"]: r["samples"] for r in read(root / "data/Pooled/counts.csv")}
ref = nib.load(out / "dynamic/significant.nii.gz")
rows = []


def load(file):
    im = nib.load(file)
    assert im.shape == ref.shape and np.allclose(im.affine, ref.affine)
    return im.get_fdata()


for k in ["dynamic", "static", "contrast", "matched"]:
    p = out / k
    info = json.loads((p / "run.json").read_text())
    assert info["n_iters"] == 10000 and info["alpha"] == 0.05 and info["cdt"] == 0.001
    lp = load(p / "cluster_logp_FWE.nii.gz")
    assert np.isfinite(lp).all()
    total = np.zeros(lp.shape)
    single = k in ["dynamic", "static"]
    size = (
        counts[k] if single else counts[k + "_dynamic"] + " vs " + counts[k + "_static"]
    )
    for name in (
        ["significant"] if single else ["dynamic_gt_static", "static_gt_dynamic"]
    ):
        a = load(p / (name + ".nii.gz"))
        assert np.isin(a, [0, 1]).all()
        total += a
        labs, n = label(a)
        peaks = read(p / (name + ".csv"))
        assert n == len(peaks)
        for r in peaks:
            pt = tuple(
                np.rint(
                    nib.affines.apply_affine(
                        np.linalg.inv(ref.affine), [float(r[i]) for i in "xyz"]
                    )
                ).astype(int)
            )
            assert labs[pt] == int(r["id"]) and int(
                (labs == labs[pt]).sum() * 8
            ) == int(r["mm3"])
            step = nib.load(p / "cluster_logp_FWE.nii.gz").dataobj.slope
            assert abs(lp[pt] + np.log10(float(r["p_cluster_FWE"]))) <= step / 2 + 1e-6
        rows.append(
            [k, size, name, n, int(a.sum()), int(a.sum() * 8), round(info["min_p"], 6)]
        )
    assert np.array_equal(total, lp > -np.log10(0.05))
a = load(out / "overlap.nii.gz")
assert np.array_equal(
    a,
    load(out / "dynamic/significant.nii.gz") * load(out / "static/significant.nii.gz"),
)
n = label(a, np.ones((3, 3, 3)))[1]
assert n == len(read(out / "overlap.csv"))
rows.append(["overlap", "", "descriptive", n, int(a.sum()), int(a.sum() * 8), ""])
with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "analysis samples direction components voxels mm3 min_p_FWE_whole_test".split()
    )
    w.writerows(rows)
print(rows)
