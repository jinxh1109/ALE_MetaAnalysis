"""Render pooled ALE volumes and format their tables. Run after check_pooled.py."""

import csv, json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import label, map_coordinates
from nilearn import datasets
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

src = Path(__file__).resolve().parents[1] / "results/Pooled_10000"
out = src / "figures"
out.mkdir(exist_ok=True)
groups = ["dynamic", "static"]
ref = nib.load(src / "overlap.nii.gz")


def read(p):
    a = nib.load(p)
    assert a.shape == ref.shape and np.allclose(a.affine, ref.affine)
    return a.get_fdata()


def rows(p):
    with (src / p).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


labs = [label(read(src / g / "significant.nii.gz") > 0)[0] for g in groups]
both = ref.get_fdata() > 0
assert np.array_equal(both, (labs[0] > 0) & (labs[1] > 0))
zs = [np.where(l > 0, read(src / g / "z.nii.gz"), 0) for g, l in zip(groups, labs)]
labs.append(label(both, np.ones((3, 3, 3)))[0])
cm = mpl.colors.LinearSegmentedColormap.from_list(
    "z", ["#b30a34", "#f03c15", "#ff9700", "#ffe751"]
)
norm = mpl.colors.Normalize(3, 15)
assert max(x.max() for x in zs) <= 15
colors = ["#038aac", "#ee9034", "#752f95"]
palette = np.array([mpl.colors.to_rgb(c) for c in colors])
mpl.rcParams.update(
    {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": "#172632"}
)
titles = ["Dynamic stimuli", "Static stimuli", "Dynamic and static map overlap"]


def export(fig, name, dpi):
    fig.savefig(out / (name + ".png"), dpi=dpi)
    fig.savefig(out / (name + ".pdf"), dpi=300)
    plt.close(fig)


def key(fig, black=False):
    col = "white" if black else "#172632"
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm, cm),
        cax=fig.add_axes([0.133, 0.052, 0.252, 0.016]),
        orientation="horizontal",
        ticks=range(3, 16, 2),
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, length=2, colors=col)
    fig.text(0.037, 0.052, "A–B    Z", weight="bold", size=11, color=col)
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(colors, ["Dynamic only", "Static only", "Overlap"])
        ],
        loc="lower center",
        bbox_to_anchor=(0.71, 0.033),
        ncol=3,
        frameon=False,
        fontsize=11,
        columnspacing=1.4,
        handlelength=1,
        labelcolor=col,
    )


# Orthographic surface renderer. Pixel depth determines the visible triangle.
# Linear interpolation for lighting only. Map values use nearest vertex.
def raster(v, f, sg):
    W, H = 1120, 780
    px = v[:, 1] * sg * 5 + W / 2
    py = H / 2 - v[:, 2] * 5
    depth = v[:, 0] * sg
    zbuf = np.full((H, W), -np.inf)
    verts = np.full((H, W), -1, int)
    rgb = np.zeros((H, W))
    tri = v[f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.sum(nn * tri.mean(1)) < 0:
        nn = -nn
    nv = np.zeros_like(v)
    for k in range(3):
        np.add.at(nv, f[:, k], nn)
    nv /= np.linalg.norm(nv, axis=1)[:, None]
    illumination = np.clip(nv @ np.array([sg * 0.82, -sg * 0.25, 0.51]), 0, 1)
    light = 0.52 + 0.36 * illumination - 0.113 * np.tanh(sulc)
    for start in range(0, len(f), 256):
        faces = f[start : start + 256]
        x, y = px[faces], py[faces]
        xmin = np.ceil(x.min(1)).astype(int)
        ymin = np.ceil(y.min(1)).astype(int)
        dx = x.max(1).astype(int) - xmin + 1
        dy = y.max(1).astype(int) - ymin + 1
        cnt = dx * dy
        ii = np.repeat(np.arange(len(cnt)), cnt)
        seq = np.arange(len(ii)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        X = xmin[ii] + seq % dx[ii]
        Y = ymin[ii] + seq // dx[ii]
        a, b, c = x.T
        d, e, g = y.T
        den = (e - g) * (a - c) + (c - b) * (d - g)
        den[den == 0] = np.nan
        u = ((e - g)[ii] * (X - c[ii]) + (c - b)[ii] * (Y - g[ii])) / den[ii]
        w = ((g - d)[ii] * (X - c[ii]) + (a - c)[ii] * (Y - g[ii])) / den[ii]
        inside = (u >= 0) & (w >= 0) & (u + w <= 1)
        X, Y = X[inside], Y[inside]
        ids = faces[ii[inside]]
        bary = np.column_stack([u[inside], w[inside], 1 - u[inside] - w[inside]])
        z = (depth[ids] * bary).sum(1)
        np.maximum.at(zbuf, (Y, X), z)
        ok = z == zbuf[Y, X]
        Y, X = Y[ok], X[ok]
        verts[Y, X] = ids[ok, bary[ok].argmax(1)]
        rgb[Y, X] = (light[ids[ok]] * bary[ok]).sum(1)
    return verts, rgb


def surface():
    global sulc
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    fig, axes = plt.subplots(
        3, 5, figsize=(12.8, 8.15), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.65]}
    )
    fig.subplots_adjust(0.014, 0.108, 0.986, 0.93, wspace=0.012, hspace=0.27)
    for ax in axes.flat:
        ax.axis("off")
    for ax, ttl in zip(
        axes[0],
        ["Left lateral", "Right lateral", "Left medial", "Right medial", "Ventral"],
    ):
        fig.text(
            (ax.get_position().x0 + ax.get_position().x1) / 2,
            0.967,
            ttl,
            ha="center",
            fontsize=12,
        )
    for i, title in enumerate(titles):
        fig.text(
            0.024,
            axes[i, 0].get_position().y1 + 0.006,
            "ABC"[i] + "    " + title,
            fontsize=13,
            weight="bold",
        )
        ax = axes[i, 4]
        ax.set(xlim=(-87, 87), ylim=(-115, 95))
        ax.set_aspect("equal")
        ax.text(-84, 79, "L", size=9)
        ax.text(75, 79, "R", size=9)
    sampled = [set() for _ in labs]
    shown = [set() for _ in labs]
    mixed = 0
    for j, h in enumerate(["left", "right"]):

        def surf(key):
            return nib.load(fs[key + "_" + h]).agg_data()

        v, f = surf("infl")
        v = v.astype(float)
        sulc = surf("sulc")
        white, pial = surf("white")[0], surf("pial")[0]
        points = np.array([white * (1 - q) + pial * q for q in np.linspace(0, 1, 11)])
        ijk = nib.affines.apply_affine(np.linalg.inv(ref.affine), points).transpose(
            2, 0, 1
        )

        def sample(x):
            return map_coordinates(x, ijk, order=0, mode="constant")

        ids = [sample(l) for l in labs]
        for a, s in zip(ids, sampled):
            s.update(np.unique(a))
        values = [sample(z) for z in zs]
        marks = [z.max(0) for z in values]
        sources = [a[z.argmax(0), np.arange(len(v))] for a, z in zip(ids, values)]
        d, s = [a.any(0) for a in ids[:2]]
        common = ids[2].any(0)
        cat = d.astype(int) + 2 * s.astype(int)
        # For distinct-depth hits, show the active sample closest to mid-cortex.
        # Exact distance ties favor the pial side.
        conflict = (d & s) & ~common
        order = [5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 0]
        codes = (ids[0] > 0).astype(int) + 2 * (ids[1] > 0)
        near = codes[order][:, conflict]
        cat[conflict] = near[(near > 0).argmax(axis=0), np.arange(near.shape[1])]
        assert np.array_equal(cat == 3, common)
        assert np.array_equal(cat > 0, d | s)
        print(
            h,
            "conflicts, dynamic, static:",
            conflict.sum(),
            (cat[conflict] == 1).sum(),
            (cat[conflict] == 2).sum(),
        )
        mixed += int(conflict.sum())
        marks.append(cat)
        sources.append(ids[2].max(0))
        for col, sg in [(j, 2 * j - 1), (j + 2, 1 - 2 * j), (4, 1)]:
            mesh = (
                np.column_stack([-pial[:, 2], -pial[:, 1] - 10, pial[:, 0]]).astype(
                    float
                )
                if col == 4
                else v
            )
            pix, gray = raster(mesh, f, sg)
            valid = pix >= 0
            raw = np.full((*pix.shape, 4), 255, dtype=np.uint8)
            raw[valid, :3] = (np.clip(gray[valid, None], 0, 1) * 255).astype(np.uint8)
            if col == 4:
                raw[~valid, 3] = 0
            for i, m in enumerate(marks):
                img = raw.copy()
                hit = valid & (m[pix] > 0)
                k = pix[hit]
                shown[i].update(np.unique(sources[i][k]))
                img[hit, :3] = 255 * (
                    cm(norm(m[k]))[:, :3] if i < 2 else palette[m[k] - 1]
                )
                if col == 4:
                    axes[i, col].imshow(
                        np.rot90(img, -1),
                        extent=(-78, 78, -122, 102),
                        interpolation="antialiased",
                    )
                else:
                    axes[i, col].imshow(img, interpolation="antialiased")
    key(fig)
    export(fig, "Pooled_surface", 400)
    with open(out / "projection_QC.csv", "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["group", "cluster", "volume_mm3", "sampled", "visible_in_render"])
        for name, lab, s, vis in zip(groups + ["overlap"], labs, sampled, shown):
            for k in sorted(set(np.unique(lab)) - {0}):
                w.writerow([name, k, int((lab == k).sum() * 8), k in s, k in vis])
                if k not in vis:
                    print(name, "not visible", k)
    print("Separate-depth vertices:", mixed, "Output:", out)


def slices():
    bg = datasets.load_mni152_template(resolution=1)
    T = bg.get_fdata()
    T /= T.max()
    fig, axes = plt.subplots(3, 4, figsize=(12.8, 10.6), facecolor="#080d12")
    fig.subplots_adjust(0.015, 0.114, 0.985, 0.95, wspace=0.015, hspace=0.32)

    def section(obj, data, y, step):
        x, z = np.meshgrid(np.arange(-90, 91, step), np.arange(-66, 85, step))
        ijk = nib.affines.apply_affine(
            np.linalg.inv(obj.affine), np.stack([x, x * 0 + y, z], -1)
        )
        return map_coordinates(data, ijk.transpose(2, 0, 1), order=0), [
            -90 - step / 2,
            90 + step / 2,
            -66 - step / 2,
            84 + step / 2,
        ]

    cat = (labs[0] > 0).astype(int) + 2 * (labs[1] > 0)
    assert np.array_equal(cat == 3, both)
    for i, ys in enumerate(
        [[-68, -46, -6, 22], [-62, -50, -8, 12], [-68, -50, -6, 22]]
    ):
        fig.text(
            0.027,
            axes[i, 0].get_position().y1 + 0.008,
            "ABC"[i] + "    " + titles[i],
            color="white",
            weight="bold",
            size=14,
        )
        for ax, y in zip(axes[i], ys):
            ax.axis("off")
            u, e = section(bg, T, y, 1)
            ax.imshow(
                np.ma.masked_less(u, 0.06),
                extent=e,
                origin="lower",
                cmap="gray",
                vmin=-0.12,
                vmax=1.05,
                interpolation="bilinear",
            )
            v, e = section(ref, zs[i] if i < 2 else cat, y, 2)
            ax.imshow(
                np.ma.masked_equal(v, 0),
                extent=e,
                origin="lower",
                interpolation="nearest",
                cmap=cm if i < 2 else mpl.colors.ListedColormap(colors),
                norm=norm if i < 2 else mpl.colors.Normalize(0.5, 3.5),
            )
            for x, side in [(-85, "L"), (85, "R")]:
                ax.text(x, 7, side, ha="center", color="white", weight="bold")
            ax.text(0, -74, f"y = {y} mm", color="white", ha="center", size=11)
            if i < 2:
                for r in rows(groups[i] + "/significant.csv"):
                    if float(r["y"]) != y:
                        continue
                    x, z = float(r["x"]), float(r["z"])
                    s = {
                        "Temporal_Mid_L": "MTG",
                        "Fusiform_R": "FG",
                        "Hippocampus_R": "HPC",
                        "Frontal_Inf_Tri_R": "IFGtri",
                        "Precuneus_L": "PCu",
                        "Amygdala_L": "AMY",
                        "Supp_Motor_Area_R": "SMA",
                        "Frontal_Inf_Oper_R": "IFGop",
                    }[r["AAL3"]]
                    xy = (67 if x > 0 else -67, 60 if z >= 0 else -51)
                    if s == "SMA":
                        xy = (-50, 68)
                    if s == "PCu":
                        xy = (-53, 62)
                    ax.annotate(
                        s,
                        (x, z),
                        xytext=xy,
                        ha="center",
                        color="white",
                        weight="bold",
                        size=10,
                        bbox=dict(fc="#080d12", ec="none", pad=1.5),
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.2),
                    )
    key(fig, True)
    export(fig, "Pooled_slices", 400)


from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA, WD_TABLE_ALIGNMENT as TA


def table():
    names = dict(
        Temporal_Mid="Middle temporal gyrus",
        Frontal_Sup_Medial="Medial superior frontal gyrus",
        Frontal_Inf_Tri="Inferior frontal gyrus, pars triangularis",
        Fusiform="Fusiform gyrus",
        Temporal_Inf="Inferior temporal gyrus",
        Hippocampus="Hippocampus",
        Temporal_Sup="Superior temporal gyrus",
        Precuneus="Precuneus",
        Rectus="Gyrus rectus",
        Amygdala="Amygdala",
    )

    def region(k):
        name, side = k.rsplit("_", 1)
        return side + " " + names[name]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = sec.right_margin = Mm(14)
    sec.top_margin = sec.bottom_margin = Mm(14)

    def run(p, text, size=10.5, bold=False, ital=False):
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = ital

    def fmt(p, center=False, line=14):
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = Pt(line)
        p.alignment = Align.CENTER if center else Align.LEFT

    p = doc.add_paragraph()
    fmt(p, True, 19)
    run(p, "Table. ", 13, True)
    run(p, "Pooled ALE results for dynamic and static social visual stimuli", 12.5)
    p.paragraph_format.space_after = Pt(5)
    t = doc.add_table(rows=0, cols=7)
    t.autofit = False
    t.alignment = TA.CENTER
    for col, width in zip(t.columns, [14, 23, 18, 15, 15, 15, 82]):
        col.width = Mm(width)

    def edge(cell, side, w):
        b = OxmlElement("w:tcBorders")
        e = OxmlElement("w:" + side)
        for attr, val in [("val", "single"), ("sz", str(w)), ("color", "111111")]:
            e.set(qn("w:" + attr), val)
        b.append(e)
        cell._tc.get_or_add_tcPr().append(b)

    def put(c, s, center=False, b=False, size=10.5, line=16.5):
        p = c.paragraphs[0]
        fmt(p, center, line)
        run(p, s, size, b)
        c.vertical_alignment = VA.CENTER

    a = t.add_row().cells
    b = t.add_row().cells
    for j, title in [
        (0, "No."),
        (1, "Size (mm³)"),
        (2, "Mean z"),
        (6, "Anatomical label (AAL3)"),
    ]:
        c = a[j].merge(b[j])
        put(c, title, True, True, 10.5)
        edge(c, "top", 12)
        edge(b[j], "bottom", 7)
    c = a[3].merge(a[5])
    put(c, "MNI coordinates (mm)", True, True, 10)
    edge(c, "top", 12)
    edge(c, "bottom", 5)
    for i, v in enumerate("xyz", 3):
        put(b[i], v, True, False, 10.5)
        edge(b[i], "bottom", 7)

    def head(title):
        r = t.add_row().cells
        put(r[0].merge(r[-1]), title, b=True, size=11, line=18)

    def row(vals):
        for j, (c, v) in enumerate(zip(t.add_row().cells, vals)):
            put(c, v, j < 6, size=9.5 if j == 6 else 10)

    def co(x, prec):
        return f"{x:.{prec}f}".replace("-", "−")

    names.update(
        Precentral="Precentral gyrus",
        Occipital_Mid="Middle occipital gyrus",
        Frontal_Inf_Oper="Inferior frontal gyrus, pars opercularis",
        Thal_PuI="Thalamus, inferior pulvinar",
        Supp_Motor_Area="Supplementary motor area",
        Occipital_Inf="Inferior occipital gyrus",
    )
    for i, g in enumerate(groups):
        head(
            "AB"[i]
            + ".  "
            + titles[i]
            + [" (51 samples)", " (100 samples)"][i]
            + "  —  ALE peaks"
        )
        for r in sorted(rows(g + "/significant.csv"), key=lambda x: -int(x["mm3"])):
            k = int(r["id"])
            roi = labs[i] == k
            assert roi.sum() * 8 == int(r["mm3"])
            row(
                [
                    "AB"[i] + f"{k:02}",
                    f"{int(r['mm3']):,}",
                    f"{zs[i][roi].mean():.2f}",
                    *[co(float(r[x]), 0) for x in "xyz"],
                    region(r["AAL3"]),
                ]
            )
    head("C.  Spatial overlap of dynamic and static maps  —  geometric centroids")
    for r in sorted(rows("overlap.csv"), key=lambda x: -int(x["mm3"])):
        row(
            [
                f"C{int(r['id']):02}",
                f"{int(r['mm3']):,}",
                "—",
                *[co(float(r["centroid_" + x]), 2) for x in "xyz"],
                region(r["AAL3"]),
            ]
        )
    head("D.  Two-sided ALE subtraction tests")
    for k, txt in [
        ("contrast", "Pooled (50 vs. 99)"),
        ("matched", "Category-matched (45 vs. 45)"),
    ]:
        info = json.loads((src / k / "run.json").read_text())
        assert all(
            not rows(k + "/" + d + ".csv")
            for d in ["dynamic_gt_static", "static_gt_dynamic"]
        )
        r = t.add_row().cells
        left = r[0].merge(r[5])
        put(left, txt, line=17)
        put(
            r[6],
            f"No significant clusters (min. p = {info['min_p']:.4f})",
            size=9.5,
            line=17,
        )
    for cell in [left, r[6]]:
        edge(cell, "bottom", 12)
    for text in [
        "A and B report one peak per cluster. Mean Z is the mean uncorrected voxelwise Z within the cluster. C reports descriptive overlap without an independent significance test. Labels refer to the nearest AAL3 voxel. L = left, R = right.",
        "The cluster-forming threshold was p < .001, with cluster-level FWE p < .05 and 10,000 iterations. D reports the smallest corrected p across both directions. The matched analysis used one stratified subsample.",
    ]:
        p = doc.add_paragraph()
        fmt(p, line=11)
        p.paragraph_format.space_before = Pt(4)
        run(p, text, 9)
    doc.save(out / "Pooled_table.docx")


if __name__ == "__main__":

    slices()
    table()
    surface()
