"""仅用同一批聚合 JSON 和数值 NPZ 重画四张 300 dpi 群体图。"""

import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import numpy as np
from PIL import Image, ImageStat

from pipeline import ROOT, check_storage, is_link, sha256_file

INK, GREY, GRID = "#152D45", "#52677B", "#DBE4EC"
BLUE, TEAL, GOLD, VIOLET = "#235FA5", "#00796E", "#B65519", "#784495"
PALE = "#F0F5F9"
NAMES = ["Pain-Free", "IADL Independence", "Social Participation", "Group Exercise"]
FILES = ("fig1_balance_overlap", "fig2_ate_estimators", "fig3_cate_policy", "fig4_sensitivity_quadrant")
COVARIATES = {
    "cesd10": "CES-D-10 score", "srh": "Self-rated health", "satlife": "Life satisfaction",
    "adlab_c": "ADL difficulties", "iadl": "IADL difficulties", "chronic": "Chronic illness",
    "arthre": "Arthritis", "digeste": "Digestive disease", "hibpe": "Hypertension",
    "diabe": "Diabetes", "hearte": "Heart disease", "lunge": "Lung disease", "stroke": "Stroke",
    "kidneye": "Kidney disease", "livere": "Liver disease", "sleep": "Sleep duration",
    "hospital": "Inpatient care", "doctor": "Outpatient care", "fall_down": "Falls",
    "hear": "Hearing", "eyesight_distance": "Distance vision", "marry": "Marital status",
    "rural": "Residence", "retire": "Retirement", "ins": "Health insurance", "pension": "Pension",
    "total_cognition": "Cognition", "hhcperc": "Spending per capita", "any_social": "Social participation",
    "social_cnt": "Activity count", "any_pain": "Any pain", "pain_cnt": "Pain sites",
    "no_iadl": "IADL independence", "t_age": "Age", "t_gender": "Gender", "t_edu": "Education",
    "wave_3": "Wave 3", "wave_4": "Wave 4",
}
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#B1C1D0", "xtick.color": GREY, "ytick.color": INK, "xtick.major.size": 0,
         "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 6, "grid.color": GRID,
         "grid.linewidth": .6, "legend.frameon": False, "figure.facecolor": "white",
         "axes.titleweight": "bold", "axes.titlepad": 9, "axes.titlesize": 11}


def header(fig, x, y, letter, title):
    fig.text(x, y, letter, color=TEAL, fontsize=14, fontweight="bold", va="center")
    fig.text(x+.03, y, title, fontsize=13, fontweight="bold", va="center")


def legend(fig, handles, x, y, **kwargs):
    fig.legend(handles=handles, ncols=len(handles), bbox_to_anchor=(x, y), borderaxespad=0,
               handletextpad=.45, columnspacing=1.2, **kwargs)


def forest_point(ax, row, height, color, marker="o", ms=5):
    p, lo, hi = row
    ax.plot([lo, hi], [height]*2, color=color, lw=1.5, marker="|", ms=5)
    ax.plot(p, height, marker=marker, color=color, ms=ms, mec="white", mew=.6)


def balance_overlap(fig, d, report):
    header(fig, .02, .964, "A", "Covariate balance")
    header(fig, .724, .964, "B", "Propensity overlap")
    labels = [COVARIATES[key.removeprefix("prev_")] for key in report["audit"]["strict_pre_features"]]
    methods = ["Unweighted", "Stabilized IPW", "Overlap weights", "1:1 matching"]
    colors = [GOLD, BLUE, TEAL, VIOLET]
    x_max = np.ceil((d["balance"].max()+.02)*10)/10
    y = np.arange(len(labels))
    for i, values in enumerate(d["balance"]):
        ax = fig.add_axes([.183+.174*i, .09, .16, .755])
        for j in y[::2]:
            ax.axhspan(j-.5, j+.5, color="#F3F7FA", zorder=0)
        for k, marker in enumerate(["o", "s", "D", "^"]):
            ax.scatter(values[k], y+(k-1.5)*.25, s=4.5 if marker == "D" else 7.5, color=colors[k], marker=marker,
                       linewidth=0, label=methods[k], zorder=3)
        ax.axvline(.1, color=INK, ls=(0, (4, 3)), lw=1)
        ax.set(xlim=(-.024, x_max), ylim=(len(y)-.48, -.55), title=NAMES[i])
        ax.set_xticks(np.arange(0, x_max+.001, .2))
        ax.set_yticks(y, labels if i == 0 else [], fontsize=9)
        ax.grid(axis="x")
        if i == 0:
            legend(fig, ax.get_legend_handles_labels()[0], .353, .915, loc="center",
                   markerscale=1.85, handlelength=1.2, fontsize=10)
    fig.text(.437, .036, "Absolute standardized mean difference   ·   dashed line at 0.10",
             ha="center", fontsize=9.5)
    for i, density in enumerate(d["overlap_density"]):
        ax = fig.add_axes([.775, .09+.271*(2-i), .206, .207])
        for a, color in enumerate([GOLD, BLUE]):
            ax.stairs(density[a], d["overlap_bins"], color=color, fill=True, alpha=.11)
            ax.stairs(density[a], d["overlap_bins"], color=color, label=f"A = {a}",
                      lw=1.7, ls="--" if a == 0 else "-")
        ax.set(xlim=(0, 1), ylim=(0, density.max()*1.12), ylabel="Density", title=NAMES[i])
        ax.grid(axis="y")
        ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
        if i == 0:
            legend(fig, ax.get_legend_handles_labels()[0], .864, .915, loc="center", fontsize=10)
    fig.text(.878, .036, "Out-of-fold propensity", ha="center", fontsize=9.5)


def estimators(fig, d, report):
    trials = [(0, "Pain relief"), (1, "Social initiation"), (2, "Maintained IADL"), (3, "Regained IADL")]
    parent = [0, 2, 1, 1]
    values, trial = d["estimators"]*100, d["target_trial_emulation"]*100
    lo, hi = min(values.min(), trial.min()), max(values.max(), trial.max())
    for i, blocks in enumerate(values):
        x, top = .018 + .5*(i % 2), .95 - .455*(i//2)
        header(fig, x, top, "ABCD"[i], NAMES[i])
        key = report["audit"]["axes"]["exposures"][i]
        info = report["exposures"][key]
        fig.text(x+.455, top, f"n = {info['target_population']['n']:,}", ha="right", va="center", color=GREY)
        methods = ["Crude RD", "G-computation", "PSM (" + info["PSM"]["estimand"] + ")",
                   "Stabilized IPW", "Overlap weights", "AIPW–LR", "AIPW–XGB"]
        extra = [(k, label) for k, label in trials if parent[k] == i]
        rows = list(blocks) + [trial[k] for k, _ in extra]
        labels = methods + [label for _, label in extra]
        ax = fig.add_axes([x+.129, top-.364, .267, .315])
        ax.axvline(0, color=GREY, lw=1.15, ls="--")
        ax.axhspan(4.5, 6.5, color=PALE, zorder=0)
        if extra:
            ax.axhline(6.5, color=GRID)
        for j, row in enumerate(rows):
            color = TEAL if j >= 7 else BLUE if j >= 5 else GREY
            forest_point(ax, row, j, color, marker="D" if j >= 7 else "o", ms=6 if j >= 5 else 5)
            ax.text(1.19, j, f"{row[0]:+.2f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                    color=color, va="center", ha="right", fontsize=9.6)
        ax.set(xlim=(np.floor(lo-1), np.ceil(hi+1)), ylim=(8.6, -.6))
        ax.set_yticks(range(len(labels)), labels)
        ax.grid(axis="x")
    fig.text(.5, .037, "Risk difference in percentage points (95% CI)     •     Blue: AIPW estimates     ◆     Teal: target trial subcohorts",
             ha="center", fontsize=10)


def cate_policy(fig, d, report):
    values = d["cate"] * 100
    curves = d["policy"]
    labels = ["Low", "Mid", "High", "0", "1", "0", "1", "45–59", "60–69", "70+"]
    x = np.arange(len(labels))
    capacities = d["capacities"]*100
    for i in range(2):
        left = .078 + i*.485
        header(fig, left-.05, .953, "AB"[i], NAMES[i] + "  ·  subgroup effects")
        ax = fig.add_axes([left, .592, .416, .306])
        for j, (a, b, label) in enumerate([(0, 2, "Risk tertile"), (3, 4, "Rural"), (5, 6, "Gender"),
                                          (7, 9, "Age in years")]):
            if j % 2:
                ax.axvspan(a-.5, b+.5, color=PALE, zorder=0)
            if j:
                ax.axvline(a-.5, color=GRID)
            ax.text((a+b)/2, -.2, label, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=9.6, color=INK, fontweight="bold")
        p, lo, hi = values[i].T
        ax.errorbar(x, p, yerr=[p-lo, hi-p], fmt="o", ls="none", capsize=3, lw=1.6,
                    ms=6, color=BLUE if i==0 else TEAL, mec="white", mew=.8)
        ax.axhline(0, color=GREY, ls="--", lw=1)
        ax.set(xlim=(-.5, 9.5), ylim=(np.floor(values.min()-1), max(1, np.ceil(values.max()+1))))
        ax.set_xticks(x, labels, fontsize=9)
        ax.grid(axis="y")
        if i == 0:
            ax.set_ylabel("AIPW risk difference (pp, 95% CI)")
        header(fig, left-.05, .445, "CD"[i], NAMES[i] + "  ·  policy value")
        ax = fig.add_axes([left, .146, .416, .255])
        colors = [INK, BLUE, TEAL, "#818693"]
        for j, (name, marker, ls) in enumerate([("Random", None, "--"), ("Risk-based", "o", "-"),
                                                ("Uplift–Ridge", "D", "-"), ("Uplift–XGB", None, ":")]):
            p, lo, hi = curves[i, j].T
            if j == 0:
                ax.axhspan(lo[0], hi[0], color="#E3EAF0", zorder=0)
            ax.plot(capacities, p, ls=ls, marker=marker, label=name, color=colors[j], zorder=3 if marker else 2,
                    ms=6, lw=2 if j in (1, 2) else 1.5, mec="white", mew=.6)
        ax.set_xticks(capacities, [f"{v:.0f}%" for v in capacities])
        ax.set(xlim=(8, 52), xlabel="Intervention capacity",
               ylim=(min(0, np.floor(curves[:, :, :, 0].min()-1)), np.ceil(curves[:, :, :, 0].max()+1)))
        ax.grid(axis="y")
        if i == 0:
            ax.set_ylabel("Estimated cases prevented\nper 100 allocations")
            legend(fig, ax.get_legend_handles_labels()[0], .5, .033, loc="center", fontsize=10.5)
    fig.text(.977, .033, "Band: random 95% CI", ha="right", color=GREY, va="center", fontsize=9)


def bubble_labels(ax, xy, area):
    """从预设方向选择不覆盖其他标记或文字的位置，不移动任何估计点。"""
    scale = ax.figure.dpi / 72
    centers = ax.transData.transform(xy) / scale
    cross = np.average(centers, weights=area, axis=0)
    radii = np.sqrt(area)/2
    limits = np.array(ax.bbox.extents) / scale
    boxes = []
    for j, (x, y) in enumerate(centers):
        label = "LMH"[j//4] + str(j//2 % 2) + str(j % 2)
        for distance in (13, 21, 31, 43, 54):
            for angle in (0, 180, 45, 135, -45, -135, 90, -90):
                dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                dx *= distance + radii[j] + 1
                dy *= distance + radii[j] - 5
                low = np.array([x+dx-12, y+dy-6])
                high = np.array([x+dx+12, y+dy+6])
                if (low < limits[:2]+1).any() or (high > limits[2:]-1).any():
                    continue
                if np.any((low-1 < cross) & (cross < high+1)):
                    continue
                gap = centers - np.clip(centers, low, high)
                if np.any(np.linalg.norm(gap, axis=1) < radii + 1):
                    continue
                if any((high >= a).all() and (low <= b).all() for a, b in boxes):
                    continue
                boxes.append((low, high))
                ax.annotate(label, xy[j], xytext=(dx, dy), textcoords="offset points",
                            color=INK, ha="center", va="center", fontsize=9.3, fontweight="bold",
                            bbox=dict(fc="white", ec="none", pad=.3, alpha=.9),
                            arrowprops=dict(arrowstyle="-", color=GREY, lw=.7, shrinkA=1, shrinkB=radii[j]+1))
                break
            else:
                continue
            break
        else:
            raise ValueError("Cannot fit subgroup labels")


def sensitivity_quadrant(fig, d, report):
    header(fig, .019, .946, "A", "Sensitivity of adjusted risk differences")
    header(fig, .57, .946, "B", "Pain-Free  ·  risk and estimated benefit")
    ax = fig.add_axes([.172, .186, .211, .658])
    rows = np.stack([d["estimators"][:3, 5], d["overcontrol_current_symptoms"],
                     d["early_t2_t3"], d["pandemic_t4"]], axis=1)*100
    ax.set(xlim=(np.floor(rows.min()-1), np.ceil(rows.max()+1)), ylim=(14.6, -.6))
    ax.axvline(0, ls="--", lw=1, color=GREY, zorder=1)
    ax.grid(axis="x")
    ax.set_yticks([])
    ax.set_xlabel("Risk difference (pp, 95% CI)")
    trans = ax.get_yaxis_transform()
    for x, label in [(1.27, "Point"), (1.61, "CI limit")]:
        ax.text(x, 1.025, label, transform=ax.transAxes, ha="center", fontsize=9, color=GREY)
    ax.text(1.44, 1.09, "E-value", transform=ax.transAxes, ha="center", fontweight="bold")
    for i, values in enumerate(rows):
        y = 5*i
        ax.axhspan(y-.49, y+.49, xmin=-.7, xmax=1.77, color=PALE, clip_on=False, zorder=2)
        ax.text(-.69, y, NAMES[i], fontweight="bold", va="center", transform=trans, zorder=3)
        for j, col in enumerate([1.27, 1.61]):
            ax.text(col, y, f"{d['e_value'][i, j]:.2f}", ha="center", va="center",
                    fontweight="bold", transform=trans)
        for k, name in enumerate(["Main analysis", "Current symptoms", "Early (t = 2, 3)", "2018–20 (t = 4)"]):
            ax.text(-.04, y+k+1, name, ha="right", va="center", fontsize=9.7, transform=trans)
            forest_point(ax, values[k], y+k+1, BLUE if k == 0 else GREY, "D" if k == 0 else "o")
    point, bound = d["e_value"][3, :2]
    fig.text(.025, .077, f"Group Exercise E-value: {point:.2f} (point), {bound:.2f} (nearest CI limit).",
             color=GREY, fontsize=9)
    fig.text(.025, .035, "Additional adjustment includes current CES-D-10 and self-rated health.", color=GREY, fontsize=9)

    ax = fig.add_axes([.629, .239, .349, .60])
    cells = d["quadrant"][0]
    xy, n = cells[:, :2], cells[:, 4]
    xbar, ybar = np.average(xy, weights=n, axis=0)
    ax.axvline(xbar, ls="--", lw=1, color=GREY)
    ax.axhline(ybar, ls="--", lw=1, color=GREY)
    ax.set(xlabel="Predicted risk of screening positive (%)", ylabel="Estimated cases prevented per 100",
           xlim=(xy[:, 0].min()-4, xy[:, 0].max()+4), ylim=(xy[:, 1].min()-2, xy[:, 1].max()+2))
    # 自动定位器会额外生成视区外的刻度。只保留实际绘制的标签再做边界检查。
    ax.set_xticks([v for v in ax.get_xticks() if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]])
    ax.set_yticks([v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]])
    ax.grid()
    factor = .044
    ax.scatter(*xy.T, s=n*factor, color=np.repeat([TEAL, BLUE, GOLD], 4), alpha=.85,
               edgecolors="white", lw=.7, zorder=3)
    bubble_labels(ax, xy, n*factor)
    handles = [ax.scatter([], [], s=v*factor, color="#7793A8", label=f"{v:,}") for v in [500, 2000, 4000]]
    legend(fig, handles, .806, .12, loc="center", title="Eligible observations per subgroup", fontsize=9)
    fig.text(.806, .874, "Dashed lines show population means", ha="center", color=GREY, fontsize=9.7)
    fig.text(.806, .026, "Code: risk tertile (L, M, H), Rural (0/1), Gender (0/1)",
             ha="center", fontsize=9, color=GREY)


def verify(path, size):
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        dpi = im.info["dpi"]
        if im.format != "PNG" or im.size != tuple(round(x*300) for x in size) or not np.allclose(dpi, 300, atol=.01):
            raise ValueError("Unexpected PNG format, resolution or DPI")
        if min(ImageStat.Stat(im.convert("RGB")).stddev) < 5:
            raise ValueError("Empty plot")
        print(f"{path.name}  {im.width} x {im.height}  {dpi[0]:.1f} dpi")


def render(run, report, d):
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    warnings.filterwarnings("error", message=r"Glyph .* missing.*")
    plt.rcParams.update(STYLE)
    specs = [(balance_overlap, (11.4, 9)), (estimators, (12, 7.5)),
             (cate_policy, (12, 7.5)), (sensitivity_quadrant, (12, 6.8))]
    folder = run / "fig"
    if is_link(folder) or (folder / ".git").exists():
        raise ValueError("Unsafe figure directory")
    folder.mkdir(exist_ok=True)
    for name, (draw, size) in zip(FILES, specs):
        fig = plt.figure(figsize=size, dpi=300)
        draw(fig, d, report)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for obj in fig.findobj(Text):
            if not obj.get_visible() or not obj.get_text():
                continue
            rect = obj.get_window_extent(renderer)
            if "_" in obj.get_text() or not all(fig.bbox.contains(*pt) for pt in rect.get_points()):
                raise ValueError(f"Check label in {name}: {obj.get_text()}")
        path = folder / (name + ".png")
        if is_link(path) or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Unsafe figure file")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        verify(path, size)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--allow-unprotected", action="store_true")
    args = parser.parse_args()
    root = check_storage(ROOT / "runs", args.allow_unprotected)
    run = ROOT / args.run
    if run.parent.resolve() != root or is_link(run) or not re.fullmatch(r"causal_\d{8}T\d{12}Z", run.name):
        raise ValueError("Expected a local runs/causal_<UTC> directory")
    source, arrays = run / "causal_results.json", run / "causal_plot_data.npz"
    if any(is_link(p) or not p.is_file() or p.stat().st_nlink != 1 for p in (source, arrays)):
        raise ValueError("Expected regular aggregate files")
    report = json.loads(source.read_text(encoding="utf-8"))
    if sha256_file(arrays) != report["audit"]["plot_data_sha256"]:
        raise ValueError("The aggregate files do not belong to the same analysis")
    with np.load(arrays, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Expected finite numeric arrays")
    with TemporaryDirectory(dir=run) as cache:
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=cache)
        render(run, report, data)
    print(f"Figures: runs/{run.name}/fig  Render and verify: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
