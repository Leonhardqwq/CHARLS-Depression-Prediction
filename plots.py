"""从本地运行目录重画八张图和离线看板，不读取访谈表，也不拟合模型。"""
import argparse, base64, json, os
from html import escape
from pathlib import Path
from string import Template
import numpy as np
from PIL import Image

os.environ.update(MPLCONFIGDIR=str(Path(__file__).resolve().parent / ".mpl"), MPLBACKEND="Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator

MODELS = ("LR", "DT", "RF", "XGBoost", "GBT", "AdaBoost", "SVM", "KNN")
FIGURES = ("roc", "pr", "cal_dca", "lasso", "boruta", "shap_bar", "shap_beeswarm", "shap_force")
INK, MUTED, RED, BLUE = "#192C43", "#64748B", "#C43D57", "#2365AB"
COLORS = dict(zip(MODELS, ("#0A827B", "#9C718E", "#4879AC", "#592C89", "#CE591B", "#94902C", "#BD3B68", "#788597")))
STYLES = dict(zip(MODELS, ("--", ":", "-.", "-", "--", "-.", ":", "-")))
STYLE = {"font.size": 10, "axes.labelcolor": INK, "text.color": INK,
         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#BDCAD7",
         "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False,
         "axes.axisbelow": True, "grid.color": "#E7ECF3", "grid.linewidth": .7,
         "axes.titleweight": "bold", "axes.titlepad": 12, "figure.facecolor": "white"}

def performance_plot(r, kind):
    fig, ax = plt.subplots(figsize=(7.3, 4.9), layout="constrained")
    key = "auroc" if kind == "roc" else "auprc"
    labels = ("1 − specificity", "Sensitivity") if kind == "roc" else ("Recall", "Precision")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    else:
        ax.axhline(r["prev"], color=MUTED, lw=1, ls="--")
    ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1), ylim=(0, 1.01))
    ax.grid()
    for k in sorted(r["models"], key=lambda k: -r["models"][k][key]):
        ax.plot(*r[kind][k], color=COLORS[k], ls=STYLES[k], lw=2 if k == r["best_model"] else 1.45,
                label=f"{k:9} {r['models'][k][key]:.3f}", zorder=4 if k == r["best_model"] else 2)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), title="AUROC" if kind == "roc" else "AP",
              prop={"family": "DejaVu Sans Mono", "size": 9}, labelspacing=1)
    return fig

def calibration_plot(r, metrics):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5), layout="constrained")
    left.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    left.set(xlabel="Mean predicted risk", ylabel="Observed proportion", title="Calibration")
    right.set(xlabel="Risk threshold", ylabel="Net benefit", title="Decision curves")
    d = r["dca"]
    right.plot(d["t"], d["treat_all"], color=INK, ls="--", lw=1.2, label="Follow all")
    right.axhline(0, color=MUTED, lw=.9, ls=":", label="Follow none")
    for k in r["models"]:
        curve = metrics[k]["calibration"]
        kw = dict(color=COLORS[k], ls=STYLES[k], lw=1.6, label=k)
        left.plot(curve["predicted"], curve["observed"], marker="o", ms=3.8, **kw)
        right.plot(d["t"], d[k], **kw)
    right.set(xlim=(0, .60), ylim=(-.03, max(.05, 1.15 * r["prev"])))
    left.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    left.grid()
    right.grid()
    right.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=9)
    return fig

def lasso_plot(r):
    info = r["lasso"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    xs, ys = info["path_alphas"], np.array(info["path_coef"])
    for j in range(ys.shape[1]):
        left.plot(xs, ys[:, j], color=(BLUE, COLORS["LR"], RED, COLORS["XGBoost"])[j % 4], lw=1, alpha=.55)
    pairs = sorted((float(k), v) for k, v in info["alpha_cv"].items())
    right.plot(*zip(*pairs), marker="o", lw=2, color=COLORS["XGBoost"])
    left.set(title="Coefficient paths", ylabel="Standardized coefficient")
    right.set(title="Three-fold CV" if r["mode"] == "replay" else "Mean inner CV across outer folds", ylabel="Mean AUROC")
    right.yaxis.set_major_locator(MaxNLocator(6))
    label = "Selected" if r["mode"] == "replay" else "Median across folds"
    for ax, ticks in [(left, [10, 30, 60, 120, 240, 480]), (right, [a for a, _ in pairs])]:
        ax.axvline(info["alpha"], color=INK, ls="--", lw=1.1, label=f"{label} α = {info['alpha']:g}")
        ax.set(xscale="log", xlabel="Penalty α  (log scale)")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="y")
    right.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white", edgecolor="none")
    return fig

def importance_plot(r, boruta=False):
    b, data = r["boruta"], r["boruta"]["importance"] if boruta else r["shap_top"]
    names = sorted(data, key=data.get, reverse=True)[:15][::-1]
    fig, ax = plt.subplots(figsize=(8.3, 5.6), layout="constrained")
    palette = [COLORS["XGBoost"] if n == names[-1] else "#7090BA" for n in names]
    if boruta:
        palette = ["#0B806A" if n in b["confirmed"] else "#DE8B26" if n in b["tentative"] else "#95A6BC" for n in names]
        shadow = ax.axvline(b["shadow_max"], color=RED, lw=1.6, ls="--", label=f"Max shadow = {b['shadow_max']:.5f}", zorder=3)
        keys = [Patch(fc="#0B806A", label="Confirmed"), Patch(fc="#DE8B26", label="Tentative"),
                Patch(fc="#95A6BC", label="Other"), shadow]
        ax.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, 1.01), ncols=4,
                  fontsize=8.5, handlelength=1.7, columnspacing=1.3)
        ax.set_xlabel("Random forest importance with shadow features")
    else:
        ax.set_xlabel(f"Mean |SHAP value|  ({r['unit']})")
    bars = ax.barh(range(len(names)), [data[n] for n in names], height=.7, color=palette)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    if boruta:
        for i, name in enumerate(names):
            ax.text(.99, i, f"{data[name]:.5f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8.5, color=INK)
    else:
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    ax.margins(x=.18, y=.03)
    ax.grid(axis="x")
    return fig

def beeswarm_plot(r, data):
    import shap
    explanation = shap.Explanation(data["values"].copy(), data=data["sample"].copy(), feature_names=data["names"])
    state = np.random.get_state()
    try:
        np.random.seed(42)
        fig, axis = plt.subplots(figsize=(9.3, 6.1))
        shap.plots.beeswarm(explanation, ax=axis, show=False, max_display=15, s=10, group_remaining_features=False, plot_size=None)
        axis.set_xlabel(f"SHAP value  ({r['unit']})")
        axis.tick_params(axis="y", labelsize=9)
        fig.tight_layout()
        return fig
    finally:
        np.random.set_state(state)

def force_plot(r, data):
    effects = np.asarray(data["values"][data["case_index"]], dtype=float)
    order = np.argsort(-np.abs(effects))[:10]
    parts = [(data["names"][i], effects[i]) for i in order]
    if len(effects) > len(order):
        parts.append(("All other features", np.delete(effects, order).sum()))
    base, output = data["expected_value"], data["expected_value"] + effects.sum()
    positive, negative = [v for _, v in parts if v > 0], [v for _, v in parts if v < 0]
    lo, hi = output - sum(positive), output - sum(negative)
    width, height = max(hi - lo, .01), (len(parts) + 1) // 2
    fig = plt.figure(figsize=(10.5, 2.4 + .32 * height), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.6, .4 + .32 * height), wspace=.1)
    ax = fig.add_subplot(grid[0, :])
    ax.set(xlim=(lo - .09 * width, hi + .09 * width), ylim=(-.3, 1.3), yticks=[])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlabel(f"Model output  ({r['unit']})")
    for col, (items, direction, color) in enumerate([(positive, 1, RED), (negative, -1, BLUE)]):
        end = output
        for value in items:
            start, tip = end - value, direction * min(.013 * width, .3 * abs(value))
            shape = [(start, 0), (end - tip, 0), (end, .3), (end - tip, .6), (start, .6), (start + tip, .3)]
            ax.add_patch(Polygon(shape, fc=color, ec="white", lw=.8))
            end = start
        panel = fig.add_subplot(grid[1, col])
        panel.axis("off")
        heading = "Largest contributions" if col == 0 else "Remaining contributions"
        panel.text(0, .96, heading, color=INK, weight="bold", va="top")
        for j, (label, value) in enumerate(parts[col * height:(col + 1) * height]):
            line = .96 - (j + 1) / (height + 1.3)
            panel.text(0, line, label, va="top", fontsize=9)
            panel.text(1, line, f"{value:+.4f}", va="top", ha="right", color=RED if value > 0 else BLUE, weight="bold")
    ax.text(.01, 1.12, "+  Higher risk", color=RED, transform=ax.transAxes, va="top", fontsize=9)
    ax.text(.99, 1.12, "−  Lower risk", color=BLUE, transform=ax.transAxes, va="top", ha="right", fontsize=9)
    ax.axvline(output, ymin=.15, ymax=.65, color=INK, lw=1)
    ax.text(output, .82, f"f(x) = {output:.3f}", ha="center", weight="bold")
    ax.text(.5, 1.12, f"Base value = {base:.3f}     /     Predicted risk = {r['force_case']['pred']:.1%}",
            transform=ax.transAxes, ha="center", color=MUTED)
    return fig

def render(target, dashboard=True, allow_unprotected=False):
    """仅从 results.json、points.json 和 plot_data.npz 重画全部图表。"""
    target, folder = Path(target).resolve(), Path(target).resolve() / "fig"
    if not target.is_dir():
        raise ValueError(f"运行目录不存在：{target}")
    from pipeline import ROOT, check_storage

    runs_root = check_storage(ROOT / "runs", allow_unprotected)
    if not allow_unprotected and target.parent != runs_root.resolve():
        raise ValueError("只能重画仓库 runs/ 下的批次")

    def read(name):
        path = target / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"缺少 {path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    r, points = read("results"), read("points")
    metrics = r.get("metrics")
    settings = r.get("settings", {})
    if not settings.get("finished") or not metrics or "boruta" not in r:
        raise ValueError("results.json 缺少完成标记、指标或 Boruta 结果")
    cache_path = target / "plot_data.npz"
    if not cache_path.is_file():
        raise ValueError("缺少 plot_data.npz，无法在不重训的前提下重画")
    with np.load(cache_path, allow_pickle=False) as cache:
        required = {"shap_values", "Xs", "feature_names", "expected_value", "case_idx"}
        if not required.issubset(cache.files):
            raise ValueError("plot_data.npz 缺少完整 SHAP 绘图字段")
        data = dict(
            values=cache["shap_values"],
            sample=cache["Xs"],
            names=cache["feature_names"].astype(str).tolist(),
            expected_value=float(cache["expected_value"]),
            case_index=int(cache["case_idx"]),
        )
    if data["expected_value"] != r["shap_base"] or points["model"] != r["best_model"]:
        raise ValueError("results.json、points.json 和 plot_data.npz 不一致")
    r["unit"] = "log-odds" if r["shap_scale"] == "log_odds" else "probability"
    for path in (folder, target / "dashboard.html", *(folder / f"{k}.png" for k in FIGURES)):
        if path.is_symlink() or path.is_junction() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError("Linked output paths are not allowed")
    folder.mkdir(exist_ok=True)
    builders = (lambda: performance_plot(r, "roc"), lambda: performance_plot(r, "pr"), lambda: calibration_plot(r, metrics),
                lambda: lasso_plot(r), lambda: importance_plot(r, True), lambda: importance_plot(r),
                lambda: beeswarm_plot(r, data), lambda: force_plot(r, data))
    with plt.rc_context(STYLE):
        for name, build in zip(FIGURES, builders, strict=True):
            fig = build()
            try:
                fig.savefig(folder / f"{name}.png", dpi=210, bbox_inches="tight", pad_inches=.12)
            finally:
                plt.close(fig)
            with Image.open(folder / f"{name}.png") as png:
                png.verify()
    if dashboard:
        write_dashboard(target, r, points)

def score(point, bounds):
    ci = f"<small>{bounds[0]:.3f}–{bounds[1]:.3f}</small>" if bounds is not None else ""
    return f"{point:.3f}{ci}"

def model_table(r):
    rows = []
    for k, m in sorted(r["models"].items(), key=lambda item: -item[1]["auroc"]):
        best = k == r["best_model"]
        rows.append(f'<tr class="{"best" if best else ""}"><th scope="row">{escape(k)}{" ★" if best else ""}</th>'
            f'<td>{score(m["auroc"], m["auroc_ci"])}</td><td>{score(m["auprc"], m["auprc_ci"])}</td>'
            f'<td>{m["brier"]:.3f}</td><td>{m["sens90"]:.1%}</td><td>{m["specificity"]:.2%}</td></tr>')
    return "".join(rows)

def methods(r):
    replay, l, b = r["mode"] == "replay", r["lasso"], r["boruta"]
    tuning = ("全队列分层三折选定" if replay else "各训练折内按受访者分组三折调参。全队列解释取五折中位数")
    cut = ("取 ROC 上假阳性率首次达到或超过 10% 的点" if replay else "在特异度至少 90% 的可选阈值中取最高敏感度")
    count = r["record_draws"] if replay else r["participant_draws"]
    ci = (f"按{'记录' if replay else '受访者'}重抽样 {count:,} 次" if count else "本次未计算模型区间")
    rank = "排名为 2" if replay else "support_weak_ 为真"
    scope = f"起始年龄至少 {r['min_age']} 岁，" if r["min_age"] is not None else ""
    scale = "对数几率" if r["shap_scale"] == "log_odds" else "概率"
    return (f"<p>{scope}相邻两次访谈均有评分，起始评分低于 10，下一轮达到 10 分即记为转阳。基线总分{'纳入' if r['use_baseline_cesd'] else '不纳入'}特征。每名受访者只进入一个外层验证折。</p>"
        f"<p><b>LASSO</b>　{tuning} α = {l['alpha']:g}。五个训练折分别保留 {'、'.join(map(str, l['fold_selected']))} 列。路径图用于展示，正式选列按独立拟合的系数计算。</p>"
        f"<p><b>区间与阈值</b>　{ci}。AP 采用平均精确率。比较表{cut}，下方滑块单独演示固定阈值。</p>"
        f"<p><b>Boruta</b>　确认 {b['n_confirmed']} 项，待定 {b['n_tentative']} 项（{rank}），确认项与 LASSO 交集 {b['n_intersect_lasso']} 项。影子对照图来自另拟合的 100 棵树。</p>"
        f"<p><b>SHAP</b>　用全队列重拟合 {escape(r['shap_model'])}，抽取 {r['shap_n']:,} 条记录解释模型输出（{scale}）。力图对应抽样中预测风险最高的一条。特征贡献用于理解模型，不能据此推断因果。</p>")

def write_dashboard(target, r, points):
    lasso, base = r["lasso"], r["baselines"]
    delta, bounds = base["all_features"], base["all_features"]["delta_auroc_ci"]
    delta_note = (f"（按受访者配对重抽样 {r['participant_draws']:,} 次，95% CI {bounds[0]:.3f}–{bounds[1]:.3f}）" if bounds else "")
    titles = ["ROC 曲线", "精确率与召回率", "校准与决策曲线", "LASSO 系数路径和调参结果", "Boruta 与影子变量", "平均绝对 SHAP 值", "SHAP 值的方向与分布", "高风险样本的 SHAP 力图"]
    cards = []
    for key, title in zip(FIGURES, titles, strict=True):
        image = base64.b64encode((target / "fig" / f"{key}.png").read_bytes()).decode("ascii")
        span = "full" if key in ("cal_dca", "lasso", "shap_force") else ""
        cards.append(f'<figure class="{span}"><figcaption>{title}</figcaption><img alt="{title}" src="data:image/png;base64,{image}"></figure>')
    page = PAGE.substitute(mode="交接稿复现" if r["mode"] == "replay" else "分组嵌套验证",
        pairs=f"{r['n']:,}", people=f"{r['people']:,}", positive=f"{r['events']:,}",
        rate=f"{r['prev']:.2%}", features=r["n_feat"], kept=lasso["n_selected"],
        best=escape(r["best_model"]), rows=model_table(r), methods=methods(r),
        columns="".join(f"<span>{escape(name)}</span>" for name in lasso["selected"]),
        age=f"{base['age_sex']['auroc']:.3f}", health=f"{base['plus_health']['auroc']:.3f}",
        all_auc=f"{delta['auroc']:.3f}", delta=f"{delta['delta_auroc']:+.3f}", note=delta_note,
        cards="".join(cards), y=json.dumps(points["y"]), probabilities=json.dumps(points["p"]))
    (target / "dashboard.html").write_text(page, encoding="utf-8")

PAGE = Template("""<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">\n<title>CHARLS · 抑郁症状筛查转阳预测</title>\n<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#17293e;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}\nmain{width:min(1160px,94%);margin:auto;padding:32px 0 54px}header,.stats,.figs,.pair{display:grid;gap:16px}\nheader{grid-template-columns:1fr auto;align-items:center;border-top:4px solid #5d3488;padding:21px 0}
h1,h2,p,figure{margin:0}h1{font-size:clamp(23px,3.6vw,34px);letter-spacing:-.02em}\nheader strong{color:#5d3488;letter-spacing:.1em;font-size:13px}header aside{font-size:13px;color:#80432d;background:#ffefdb;border-radius:6px;padding:7px 13px}\nh2{font-size:19px;margin-bottom:12px}small,.quiet,p{color:#53637a}small{display:inline-block;font-size:12px;margin-left:10px}
.stats{grid-template-columns:repeat(4,1fr)}.stats article,.box,figure{background:white;border:1px solid #dfe4ed;border-radius:12px;padding:20px}\n.stats article{font-size:14px;color:#55647b}.stats b{display:block;font-size:29px;color:#17293e}.stats article:nth-child(3) b{color:#097568}
.box{margin-top:18px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}\nth,td{padding:9px 12px;border-bottom:1px solid #e8ecf2}th:first-child{text-align:left}\nthead{color:#59677c;font-size:13px;background:#f7f8fc}.best{background:#f2edfb;color:#552c80;font-weight:700}
.pair{grid-template-columns:1fr 1fr}.pair .box{min-width:0}.box p{font-size:14px;margin:8px 0}\nsummary{color:#552c80;font-weight:600;cursor:pointer;padding:8px 0}.tokens{overflow-wrap:anywhere}\n.tokens span{display:inline-block;font:13px monospace;padding:5px 8px;margin:2px;border-radius:5px;background:#eef2f7}
input{width:100%;accent-color:#633895;cursor:pointer}output{font-size:28px;color:#5d3488;font-weight:700}\n#out{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:20px}\n#out div{background:#f5f6fa;padding:8px 11px;color:#54647a;border-radius:8px;font-size:13px}\n#out b{display:block;font-size:19px;color:#192c43}#counts{color:#465773;margin-top:16px}
.figs{grid-template-columns:1fr 1fr;margin-top:18px}.full{grid-column:1/-1}figure{min-width:0}\nfigcaption{font-size:17px;font-weight:650;margin-bottom:10px}img{width:100%;height:auto;display:block}
@media(max-width:850px){.stats{grid-template-columns:1fr 1fr}.pair,.figs,header{grid-template-columns:1fr}small{display:block;margin:0}}\n@media(max-width:480px){.stats b{font-size:21px}.stats article,.box,figure{padding:12px}#out{grid-template-columns:1fr 1fr}}
</style></head>\n<body><main>\n<header><div><strong>CHARLS　/　$mode</strong><h1>下一轮抑郁症状筛查转阳预测</h1>\n<p>相邻波次访谈 · CES-D-10 · 按受访者分组的五折内部验证</p></div>\n<aside>本地使用 · 含逐条预测，请勿转发</aside></header>
<section class="stats">\n<article>访谈配对<b>$pairs</b>$people 名受访者</article><article>筛查转阳<b>$positive</b>条配对记录</article>\n<article>转阳率<b>$rate</b>相邻两轮</article><article>候选特征 → 入选<b>$features → $kept</b>全队列 LASSO</article>\n</section>
<section class="box"><h2>折外预测表现</h2><div class="scroll">\n<table><thead><tr><th>模型</th><th>AUROC <small>95% CI</small></th><th>AP <small>95% CI</small></th>\n<th>Brier</th><th>敏感度</th><th>实际特异度</th></tr></thead><tbody>$rows</tbody></table></div>
<p>★ 标记 AUROC 最高的模型。区间按本次运行设置计算，敏感度对应约 90% 的特异度。</p>\n<p><b>逻辑回归基准</b>　年龄和性别 $age　→　加自评健康 $health　→　全部特征 $all_auc。全特征相对年龄和性别 $delta$note。</p>\n</section>
<div class="pair"><section class="box"><h2>调整随访阈值 · $best</h2>\n<label for="thr">预测风险达到 <output id="value" for="thr"></output> 时提示随访</label>\n<input type="range" id="thr" min="1" max="90" step="1" value="30">
<div id="out" aria-live="polite"></div><div id="counts"></div>\n<p>滑块只改变当前模型的判定阈值。上表的各模型比较保持不变。</p>\n</section>
<section class="box"><h2>样本与计算方法</h2>$methods\n<details><summary>查看全队列入选变量（$kept 项）</summary><div class="tokens">$columns</div></details>\n</section></div>\n<section class="figs">$cards</section>
</main><script>\nconst Y=$y, P=$probabilities;\nconst get=id=>document.getElementById(id);\nconst percent=(a,b)=>b ? (100*a/b).toFixed(1)+'%' : '—';
function upd(){\n  const t=Number(get('thr').value)/100;\n  let tp=0,tn=0,fp=0,fn=0;
  for(let i=0;i<Y.length;i++){\n    if(P[i]>=t){if(Y[i]) tp++; else fp++;}\n    else if(Y[i]) fn++; else tn++;\n  }
  get('value').textContent=(t*100).toFixed(0)+'%';
  const rates=[['敏感度',percent(tp,tp+fn)],['特异度',percent(tn,tn+fp)],\n    ['阳性预测值 PPV',percent(tp,tp+fp)],['F1',percent(2*tp,2*tp+fp+fn)],\n    ['提示随访比例',percent(tp+fp,Y.length)],['提示随访记录',tp+fp]];
  get('out').innerHTML=rates.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
  get('counts').textContent='TP '+tp+'　FP '+fp+'　TN '+tn+'　FN '+fn;\n}
get('thr').addEventListener('input',upd);\nupd();\n</script></body></html>""")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="runs/<时间戳>")
    parser.add_argument("--allow-unprotected", action="store_true", help="允许临时目录或无 Git 目录运行")
    parsed = parser.parse_args()
    run = parsed.run.resolve()
    try:
        render(run, allow_unprotected=parsed.allow_unprotected)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Updated {len(FIGURES)} PNGs and dashboard.html in {run.name}")
