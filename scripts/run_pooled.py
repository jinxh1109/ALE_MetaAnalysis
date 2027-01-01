"""From repository root: python scripts/run_pooled.py [all|check|dynamic|static|contrast|matched|overlap]"""

import os

if os.name == "posix":
    import shutil, tempfile

    if shutil.disk_usage(tempfile.gettempdir()).free < 11 * 1024**3:
        tempfile.tempdir = os.getcwd()
        os.environ["TMPDIR"] = tempfile.tempdir

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import sys, json, hashlib, csv, random
import numpy as np, nibabel as nib, nimare
from scipy.ndimage import label
from nimare.utils import get_template
from nimare.dataset import Dataset
from nimare.meta.cbma.ale import ALE
from pooled_memory import PooledSubtraction
from nimare.correct import FWECorrector
from run_cross import region

assert nimare.__version__ == "0.22.1"
root = Path(__file__).resolve().parents[1]
out = root / "results/Pooled_10000"
prep = root / "data/Pooled"
seed = 20261203
mask = get_template("ale_2mm", mask="brain")
T = ["dynamic", "static"]


def table(p, cols, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)


def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf8")


def prepare():
    groups = {}
    sources = {}
    hashes = {}
    for t in T:
        groups[t] = {}
        sources[t] = {}
        for g in ["SI", "BP", "FP"]:
            p = root / f"results/{g}_10000/{g}_{t}/dataset.json"
            hashes[p.relative_to(root).as_posix()] = hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for sid, v in json.loads(p.read_text(encoding="utf-8-sig")).items():
                assert list(v["contrasts"]) == ["1"]
                c = v["contrasts"]["1"]
                co = c["coords"]
                n = c["metadata"]["sample_sizes"][0]
                assert co["space"].upper() == "MNI"
                sources[t].setdefault(sid, []).append(g)
                a = groups[t].setdefault(sid, {"n": n, "xyz": []})
                assert a["n"] == n
                for xyz in zip(*(co[k] for k in "xyz"), strict=True):
                    assert np.isfinite(xyz).all()
                    if xyz not in a["xyz"]:
                        a["xyz"].append(xyz)
    shared = set(groups[T[0]]) & set(groups[T[1]])
    subsets = {}
    rng = random.Random(seed)
    for g in ["SI", "BP", "FP"]:
        pools = [
            [s for s in sorted(groups[t]) if sources[t][s] == [g] and s not in shared]
            for t in T
        ]
        n = min(map(len, pools))
        for t, pool in zip(T, pools):
            subsets.setdefault(t, []).extend(rng.sample(pool, n))
    ds = {}
    counts = []
    for t in T:
        for key, ids in [
            (t, groups[t]),
            ("contrast_" + t, set(groups[t]) - shared),
            ("matched_" + t, subsets[t]),
        ]:
            d = {}
            rows = []
            for sid in sorted(ids):
                a = groups[t][sid]
                coords = dict(zip("xyz", zip(*a["xyz"])))
                coords["space"] = "MNI"
                d[sid] = {
                    "contrasts": {
                        "1": {"coords": coords, "metadata": {"sample_sizes": [a["n"]]}}
                    }
                }
                rows.extend(
                    [[sid, "+".join(sources[t][sid]), a["n"], *v] for v in a["xyz"]]
                )
            ds[key] = d
            counts.append([key, len(d), len(rows)])
            table(prep / (key + ".csv"), "Sample_ID domain N x y z", rows)
    table(prep / "counts.csv", "group samples foci", counts)
    dump(
        prep / "audit.json",
        dict(
            inputs=hashes,
            shared=sorted(shared),
            multidomain={
                t: {k: v for k, v in sources[t].items() if len(v) > 1} for t in T
            },
            seed=seed,
        ),
    )
    print(counts, flush=True)
    return ds


def data(d):
    return Dataset(d, target="ale_2mm", mask=mask)


def save(p, a):
    nib.save(nib.Nifti1Image(a.astype("uint8"), mask.affine), p)


def run(key, ds):
    p = out / key
    p.mkdir(parents=True, exist_ok=True)
    kw = dict(n_iters=10000, n_cores=int(os.getenv("POOL_CORES", "4")))
    pair = key not in T
    if pair:
        x, y = [ds[key + "_" + t] for t in T]
        assert not set(x) & set(y)
        r = PooledSubtraction(
            **kw, random_state=seed, voxel_thresh=0.001, vfwe_only=False
        ).fit(data(x), data(y))
    else:
        r = ALE(
            null_method="approximate", random_state=seed, n_cores=kw["n_cores"]
        ).fit(data(ds[key]))
    c = FWECorrector(
        method="montecarlo", voxel_thresh=0.001, vfwe_only=False, **kw
    ).transform(r)
    print(list(c.maps), flush=True)
    target = next(
        k
        for k in c.maps
        if k.startswith("logp_")
        and "size_level-cluster" in k.lower()
        and "corr-FWE" in k
    )
    prob = 10.0 ** (-c.get_map(target).get_fdata())
    stat = r.get_map("stat_desc-group1MinusGroup2" if pair else "stat").get_fdata()
    nib.save(c.get_map(target), p / "cluster_logp_FWE.nii.gz")
    if not pair:
        nib.save(r.get_map("z"), p / "z.nii.gz")
    for name, sign in (
        [("dynamic_gt_static", 1), ("static_gt_dynamic", -1)]
        if pair
        else [("significant", 1)]
    ):
        keep = (prob < 0.05) & (sign * stat > 0) & (mask.get_fdata() > 0)
        save(p / (name + ".nii.gz"), keep)
        labs, n = label(keep)
        rows = []
        for i in range(1, n + 1):
            v = labs == i
            pt = np.argwhere(v)[np.argmax(abs(stat[v]))]
            xyz = nib.affines.apply_affine(mask.affine, pt)
            rows.append(
                [
                    i,
                    int(v.sum() * 8),
                    *xyz,
                    region(xyz),
                    abs(stat[tuple(pt)]),
                    prob[tuple(pt)],
                ]
            )
        table(p / (name + ".csv"), "id mm3 x y z AAL3 abs_stat p_cluster_FWE", rows)
        print(key, name, n, flush=True)
    dump(
        p / "run.json",
        dict(
            **kw,
            seed=seed,
            version=nimare.__version__,
            cdt=0.001,
            alpha=0.05,
            min_p=float(prob.min()),
            map=target,
        ),
    )


def overlap():
    a, b = [nib.load(out / t / "significant.nii.gz").get_fdata() > 0 for t in T]
    save(out / "overlap.nii.gz", a & b)
    labs, n = label(a & b, np.ones((3, 3, 3)))
    rows = []
    for i in range(1, n + 1):
        pts = np.argwhere(labs == i)
        x = nib.affines.apply_affine(mask.affine, pts.mean(0))
        rows.append([i, len(pts), len(pts) * 8, *x, region(x)])
    table(
        out / "overlap.csv", "id voxels mm3 centroid_x centroid_y centroid_z AAL3", rows
    )


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert key in T + ["all", "contrast", "matched", "overlap", "check"]
    if key == "check":
        prepare()
    elif key == "overlap":
        overlap()
    else:
        ds = prepare()
        for k in (T + ["contrast", "matched"] if key == "all" else [key]):
            run(k, ds)
        if key == "all":
            overlap()
