"""CHARLS 相邻波次转阳预测。

默认运行复现交接稿的 replay 口径。显式传入 ``--nested`` 才运行修订版的
按受访者分组嵌套验证。数据、逐条预测和图表均只写入本地 runs/。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import ensemble, impute, linear_model, model_selection, neighbors, pipeline as sk_pipeline
from sklearn import preprocessing, svm, tree
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
SEED = 42
NESTED_SHAP_SEED = 1042
MODELS = ("LR", "DT", "RF", "XGBoost", "GBT", "AdaBoost", "SVM", "KNN")
TREES = ("XGBoost", "GBT", "RF", "AdaBoost", "DT")
BASELINES = ("age_sex", "plus_health", "all_features")
ALPHAS = (30.0, 60.0, 120.0, 240.0, 480.0)


@dataclass(frozen=True)
class Protocol:
    """把 replay 与 nested 的五类口径差异集中在一个对象里。"""

    mode: str

    @property
    def replay(self) -> bool:
        return self.mode == "replay"

    @property
    def shap_seed(self) -> int:
        return SEED if self.replay else NESTED_SHAP_SEED

    @property
    def interval_unit(self) -> str:
        return "record" if self.replay else "participant"

    @property
    def tentative_rule(self) -> str:
        return "ranking_ == 2" if self.replay else "support_weak_"

    @property
    def threshold_rule(self) -> str:
        if self.replay:
            return "ROC 上假阳性率首次达到或超过 10% 的点"
        return "特异度至少 90% 的可选阈值中敏感度最高的点"


def git(*args: str) -> str:
    """执行只读 Git 查询，不创建锁文件。"""

    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def is_link(path: Path) -> bool:
    junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(junction and junction())


def check_storage(out: Path, allow_unprotected: bool = False) -> Path:
    """检查本地目录的隐私边界，返回结果根目录。"""

    expected = (ROOT / "runs").resolve()
    out = out.resolve()
    protected = True
    try:
        if not (ROOT / ".git").exists():
            protected = False
        else:
            tracked = git("ls-files", "-z", "--", "data", "runs", "incoming", "submission")
            ignored = set(git("check-ignore", "--no-index", "--", "data", "runs", "incoming", "submission").splitlines())
            if tracked or not {"data", "runs", "incoming", "submission"}.issubset(ignored):
                protected = False
    except (OSError, subprocess.CalledProcessError):
        protected = False

    if not protected and not allow_unprotected:
        raise ValueError(
            "未通过本地隐私检查。请确认 data/runs/incoming/submission 未被跟踪且被 .gitignore 忽略，"
            "或仅在临时测试目录显式使用 --allow-unprotected。"
        )
    if not protected:
        print("WARNING: --allow-unprotected 已启用，当前输出目录不受仓库隐私检查保护。", flush=True)
    if not allow_unprotected and out != expected and expected not in out.parents:
        raise ValueError("默认运行只能写入仓库 runs/，自定义目录请显式使用 --allow-unprotected")

    for path in (ROOT / "data", ROOT / "runs", ROOT / "incoming", ROOT / "submission"):
        if path.exists() and (is_link(path) or (path / ".git").exists()):
            raise ValueError(f"禁止使用链接或嵌套仓库目录：{path.name}")
    return out


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested", action="store_true", help="启用按受访者分组的嵌套验证")
    parser.add_argument("--mode", choices=("replay", "nested"), help=argparse.SUPPRESS)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--min-age", type=int, help="限制基线年龄下限，例如 45")
    parser.add_argument("--without-score", action="store_true", help="不把基线 CES-D-10 总分作为特征")
    parser.add_argument("--jobs", type=int, default=16, help="并行线程数，16 是本机参考复现配置")
    parser.add_argument("--draws", type=int, default=1000, help="受访者重抽样次数，默认 1000")
    parser.add_argument("--record-draws", type=int, default=300, help="replay 模式按记录重抽样次数")
    parser.add_argument("--no-plots", action="store_true", help="不生成 PNG，但仍保存数值与审计字段")
    parser.add_argument("--no-dashboard", action="store_true", help="不生成 dashboard.html")
    parser.add_argument("--out", type=Path, help="运行根目录，默认仓库 runs/")
    parser.add_argument("--data", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true", help="仅核对队列，不训练模型")
    parser.add_argument("--allow-unprotected", action="store_true", help="允许临时目录或无 Git 目录运行")
    parser.add_argument("--explain", choices=("shap", "boruta"), nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--paper", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plots", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dashboard", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.mode and args.nested and args.mode != "nested":
        parser.error("--nested 与 --mode replay 不能同时使用")
    args.mode = args.mode or ("nested" if args.nested else "replay")
    if args.paper:
        args.mode = "replay"
    if args.models is None or len(set(args.models)) != len(args.models):
        parser.error("--models 不能重复")
    if args.jobs < 1 or args.draws < 0 or args.record_draws < 0:
        parser.error("--jobs 必须为正数，抽样次数不能为负数")
    if args.mode != "replay" and args.record_draws:
        print("提示：nested 模式不使用 --record-draws。", flush=True)
    if args.explain is None:
        args.explain = ["shap", "boruta"] if not args.no_plots and not args.check_only else []
    if "shap" in args.explain and set(args.models).isdisjoint(TREES):
        parser.error("SHAP 需要至少一个树模型，例如 --models LR XGBoost")
    if args.out is None:
        args.out = ROOT / "runs"
    elif not args.out.is_absolute():
        args.out = ROOT / args.out
    if args.data is None:
        args.data = ROOT / "data" / "charls.csv"
    elif not args.data.is_absolute():
        args.data = ROOT / args.data
    return args


def cohort(frame: pd.DataFrame, *, baseline_score: bool = True, min_age: int | None = None):
    """按 ID+wave 精确配对，构造基线阴性到下一波转阳任务。"""

    key = ["ID", "wave"]
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError("每次访谈必须有唯一的 participant ID 与 wave")
    if "cesd10_next" in frame or not frame.cesd10.dropna().between(0, 30).all():
        raise ValueError("cesd10 应在 0 到 30 之间，且输入表不能预先含 cesd10_next")

    follow = frame[key + ["cesd10"]].rename(columns={"cesd10": "cesd10_next"})
    follow["wave"] = follow.wave - 1
    pairs = frame.merge(follow, on=key, sort=False, validate="one_to_one")
    complete = pairs.dropna(subset=["cesd10", "cesd10_next"])
    negative = complete.loc[complete.cesd10 < 10]
    rows = negative if min_age is None else negative.loc[negative.age >= min_age]
    rows = rows.reset_index(drop=True)
    y = (rows.cesd10_next >= 10).astype(int)
    omit = {"ID", "wave", "householdID", "communityID", "iwy", "iwm", "bloodweight", "cesd10_next"}
    if not baseline_score:
        omit.add("cesd10")
    feature_names = [
        c for c in rows.select_dtypes(include="number").columns
        if c not in omit
    ]
    x = rows[feature_names].astype("float64")
    waves = {
        f"{int(w)}→{int(w) + 1}": {
            "n": int(len(values)),
            "events": int(values.sum()),
            "rate": float(values.mean()),
        }
        for w, values in y.groupby(rows.wave)
    }
    flow = {
        "interviews": int(len(frame)),
        "adjacent": int(len(pairs)),
        "complete": int(len(complete)),
        "negative": int(len(negative)),
        "included": int(len(y)),
        "people": int(rows.ID.nunique()),
        "events": int(y.sum()),
        "features": int(x.shape[1]),
        "by_wave": waves,
    }
    return x, y, rows.ID.reset_index(drop=True), flow


def lasso(alpha: float):
    return sk_pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(
            solver="saga", l1_ratio=1.0, alpha=alpha, max_iter=500, tol=1e-3, random_state=SEED
        ),
    )


def select_features(x: pd.DataFrame, y: pd.Series, alpha: float) -> list[str]:
    fit = lasso(alpha).fit(x, y)
    names = fit[0].get_feature_names_out()[np.abs(fit[-1].coef_[0]) > 1e-8].tolist()
    if not names:
        raise ValueError("LASSO 没有选出特征")
    return names


def tune(x: pd.DataFrame, y: pd.Series, splits):
    def score(alpha, train, test):
        fit = lasso(alpha).fit(x.iloc[train], y.iloc[train])
        return roc_auc_score(y.iloc[test], fit.predict_proba(x.iloc[test])[:, 1])

    scores = {
        alpha: float(np.mean([score(alpha, train, test) for train, test in splits]))
        for alpha in ALPHAS
    }
    return max(scores, key=scores.get), scores


def estimators(jobs: int):
    return {
        "LR": linear_model.LogisticRegression(max_iter=2000),
        "DT": tree.DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=SEED),
        "RF": ensemble.RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, n_jobs=jobs, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=jobs,
            random_state=SEED,
            eval_metric="logloss",
        ),
        "GBT": ensemble.GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
        "AdaBoost": ensemble.AdaBoostClassifier(
            n_estimators=200, learning_rate=0.05, random_state=SEED
        ),
        "SVM": svm.LinearSVC(C=0.1, max_iter=5000, random_state=SEED),
        "KNN": neighbors.KNeighborsClassifier(n_neighbors=30, n_jobs=jobs),
    }


def partitions(y: pd.Series, groups: pd.Series, folds: int):
    cv = model_selection.StratifiedGroupKFold(folds, shuffle=True, random_state=SEED)
    splits = list(cv.split(np.zeros(len(y)), y, groups))
    for train, test in splits:
        if not set(groups.iloc[train]).isdisjoint(groups.iloc[test]):
            raise ValueError("同一受访者跨越了训练折和验证折")
        if min(y.iloc[train].nunique(), y.iloc[test].nunique()) < 2:
            raise ValueError("某一折缺少正类或负类")
    held_out = np.sort(np.concatenate([test for _, test in splits]))
    if not np.array_equal(held_out, np.arange(len(y))):
        raise ValueError("每条配对记录必须恰好被留出一次")
    return splits


def evaluate(x: pd.DataFrame, y: pd.Series, groups: pd.Series, args: argparse.Namespace):
    protocol = Protocol(args.mode)
    bases = {
        "age_sex": ["age", "gender"],
        "plus_health": ["age", "gender", "srh"],
        "all_features": list(x),
    }
    oof = {name: np.full(len(y), np.nan) for name in (*args.models, *BASELINES)}
    fold_id = np.zeros(len(y), dtype=np.int16)
    details = []
    if protocol.replay:
        global_splits = model_selection.StratifiedKFold(3, shuffle=True, random_state=SEED)
        global_alpha, global_scores = tune(x, y, list(global_splits.split(x, y)))

    for fold, (train, test) in enumerate(partitions(y, groups, 5), 1):
        x_train, y_train = x.iloc[train], y.iloc[train]
        inner = None
        if protocol.replay:
            alpha, scores = global_alpha, global_scores
        else:
            inner = partitions(y_train, groups.iloc[train], 3)
            alpha, scores = tune(x_train, y_train, inner)
        selected = select_features(x_train, y_train, alpha)
        fitted = estimators(args.jobs)
        for key in oof:
            columns = bases.get(key, selected)
            name = "LR" if key in BASELINES else key
            model = linear_model.LogisticRegression(max_iter=2000) if key in BASELINES else fitted[key]
            scale = [preprocessing.StandardScaler()] if name in ("LR", "SVM", "KNN") else []
            if name == "SVM" and protocol.replay:
                model = CalibratedClassifierCV(model, cv=3, method="sigmoid")
            fit = sk_pipeline.make_pipeline(
                impute.SimpleImputer(strategy="median", add_indicator=True), *scale, model
            )
            if name == "SVM" and not protocol.replay:
                fit = CalibratedClassifierCV(fit, cv=inner, method="sigmoid")
            oof[key][test] = fit.fit(x_train[columns], y_train).predict_proba(x.iloc[test][columns])[:, 1]
        fold_id[test] = fold
        details.append(
            {
                "fold": fold,
                "held_out": int(len(test)),
                "alpha": float(alpha),
                "tuning_auc": {str(k): float(v) for k, v in scores.items()},
                "selected": selected,
            }
        )
        print(f"Fold {fold}/5 complete", flush=True)

    if not all(np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all() for pred in oof.values()):
        raise ValueError("折外预测含无效值")
    return oof, fold_id, details


def quantiles(values) -> list[float]:
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def participant_ci(y, oof, groups, draws: int, protocol: Protocol, rng: np.random.Generator):
    """按受访者整组重抽样；replay 仅保留交接稿的基准区间。"""

    _, index = np.unique(groups, return_inverse=True)
    n_people = int(index.max() + 1)
    blocks = {}
    for key, pred in oof.items():
        if protocol.replay and key not in (*BASELINES, "LR"):
            continue
        order = np.argsort(pred if protocol.replay else -pred)
        ends = np.r_[np.flatnonzero(np.diff(pred[order])), len(pred) - 1]
        blocks[key] = (order, ends)
    samples = {key: [] for key in blocks}
    for _ in range(draws):
        if protocol.replay:
            counts = rng.multinomial(n_people, np.ones(n_people) / n_people)
        else:
            counts = np.bincount(rng.integers(n_people, size=n_people), minlength=n_people)
        positive = counts[index] * y
        negative = counts[index] * (1 - y)
        if not positive.sum() or not negative.sum():
            continue
        for key, (order, ends) in blocks.items():
            tp = np.cumsum(positive[order])[ends]
            fp = np.cumsum(negative[order])[ends]
            if protocol.replay:
                auc = np.trapezoid(fp, tp) / (tp[-1] * fp[-1])
                samples[key].append((float(auc),))
            else:
                auc = np.trapezoid(np.r_[0.0, tp / tp[-1]], np.r_[0.0, fp / fp[-1]])
                precision = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0)
                ap = np.sum(np.diff(tp, prepend=0) * precision) / tp[-1]
                samples[key].append((float(auc), float(ap)))
    if not samples.get("age_sex"):
        raise ValueError("没有有效的两分类受访者重抽样")
    base = np.asarray(samples["age_sex"])[:, 0]
    result = {}
    for key, values in samples.items():
        auc = np.asarray(values)[:, 0]
        item = {"auroc": quantiles(auc), "delta_auroc": quantiles(auc - base)}
        if not protocol.replay:
            item["ap"] = quantiles(np.asarray(values)[:, 1])
        result[key] = item
    return result, len(base)


def record_ci(y, pred, metric, rng: np.random.Generator, draws: int) -> list[float]:
    scores = []
    for _ in range(draws):
        rows = rng.integers(0, len(y), len(y))
        if 0 < y[rows].sum() < len(y):
            scores.append(metric(y[rows], pred[rows]))
    if not scores:
        raise ValueError("没有有效的记录级重抽样")
    return quantiles(scores)


def performance(y, oof, groups, args, baseline_rng, model_rng):
    protocol = Protocol(args.mode)
    paired, valid = participant_ci(y, oof, groups, args.draws, protocol, baseline_rng) if args.draws else ({}, 0)
    intervals = {
        "reference": "age_sex",
        "valid_draws": int(valid),
        "intervals": paired,
        "unit": protocol.interval_unit,
    }
    if protocol.replay:
        intervals.update(
            paired=paired,
            record_draws=args.record_draws,
            unit="record",
            paired_unit="participant",
        )

    thresholds = np.linspace(0.01, 0.60, 60)
    dca = {
        "thresholds": thresholds.tolist(),
        "none": np.zeros_like(thresholds).tolist(),
        "all": (y.mean() - (1 - y.mean()) * thresholds / (1 - thresholds)).tolist(),
    }
    models, metrics, roc, pr = {}, {}, {}, {}
    ordered = sorted(oof, key=(*MODELS, *BASELINES).index)
    for key in ordered:
        pred = oof[key]
        hit = pred[:, None] >= thresholds
        dca[key] = (
            hit[y == 1].sum(0) / len(y) - hit[y == 0].sum(0) / len(y) * thresholds / (1 - thresholds)
        ).tolist()
        fpr, tpr, cuts = roc_curve(y, pred, drop_intermediate=protocol.replay)
        if protocol.replay:
            threshold_index = min(int(np.searchsorted(fpr, 0.1)), len(fpr) - 1)
        else:
            candidates = np.flatnonzero(fpr <= 0.1)
            threshold_index = int(candidates[-1]) if len(candidates) else 0
        observed, predicted = calibration_curve(y, pred, n_bins=5, strategy="quantile")
        metric = {
            "auroc": float(roc_auc_score(y, pred)),
            "ap": float(average_precision_score(y, pred)),
            "brier": float(brier_score_loss(y, pred)),
            "sensitivity": float(tpr[threshold_index]),
            "specificity": float(1 - fpr[threshold_index]),
            "threshold": float(cuts[threshold_index]) if np.isfinite(cuts[threshold_index]) else None,
            "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()},
        }
        metrics[key] = metric
        if key in BASELINES:
            continue
        ci = {}
        if protocol.replay and args.record_draws:
            ci = {
                "auroc": record_ci(y, pred, roc_auc_score, model_rng, args.record_draws),
                "ap": record_ci(y, pred, average_precision_score, model_rng, args.record_draws),
            }
        elif not protocol.replay:
            ci = paired.get(key, {})
        models[key] = {
            "auroc": metric["auroc"],
            "auroc_ci": ci.get("auroc"),
            "auprc": metric["ap"],
            "auprc_ci": ci.get("ap"),
            "brier": metric["brier"],
            "sens90": metric["sensitivity"],
            "specificity": metric["specificity"],
            "threshold": metric["threshold"],
        }
        precision, recall, _ = precision_recall_curve(y, pred)
        curve_fpr, curve_tpr, _ = roc_curve(y, pred)
        for destination, xx, yy in ((roc, curve_fpr, curve_tpr), (pr, recall, precision)):
            step = max(1, len(xx) // 200)
            destination[key] = [xx[::step].tolist(), yy[::step].tolist()]

    baselines = {
        key: {
            "auroc": metrics[key]["auroc"],
            "auroc_ci": paired.get(key, {}).get("auroc"),
            "delta_auroc": metrics[key]["auroc"] - metrics["age_sex"]["auroc"],
            "delta_auroc_ci": paired.get(key, {}).get("delta_auroc"),
        }
        for key in BASELINES
    }
    best = max(models, key=lambda key: models[key]["auroc"])
    report = {
        "models": models,
        "baselines": baselines,
        "best_model": best,
        "roc": roc,
        "pr": pr,
        "dca": {"t": dca["thresholds"], "treat_all": dca["all"], **{key: dca[key] for key in models}},
    }
    tables = {"metrics": metrics, "intervals": intervals, "decision_curves": dca}
    return report, tables


def full_lasso(x, y, folds, protocol: Protocol):
    alphas = [float(item["alpha"]) for item in folds]
    alpha = float(np.median(alphas))
    if protocol.replay:
        alpha_cv = folds[0]["tuning_auc"]
    else:
        alpha_cv = {
            alpha_key: float(np.mean([item["tuning_auc"][alpha_key] for item in folds]))
            for alpha_key in folds[0]["tuning_auc"]
        }
    selected = select_features(x, y, alpha)
    path_alphas = [480.0, 400.0, 320.0, 240.0, 180.0, 140.0, 100.0, 80.0, 60.0, 45.0, 30.0, 20.0, 10.0]
    imp = impute.SimpleImputer(strategy="median").fit(x)
    standardized = preprocessing.StandardScaler().fit_transform(imp.transform(x))
    fit = lasso(alpha)[-1].set_params(max_iter=300, tol=1e-2, warm_start=True)
    coef = np.array([fit.set_params(alpha=value).fit(standardized, y).coef_[0].copy() for value in path_alphas])
    return {
        "alpha": alpha,
        "alpha_cv": {str(k): float(v) for k, v in alpha_cv.items()},
        "selected": selected,
        "n_selected": len(selected),
        "fold_alphas": alphas,
        "fold_selected": [len(item["selected"]) for item in folds],
        "alpha_source": "global_cv" if protocol.replay else "median_outer_alpha",
        "path_alphas": path_alphas,
        "path_coef": coef.tolist(),
        "path_names": imp.get_feature_names_out().tolist(),
        "path_nonzero": (np.abs(coef) > 1e-8).sum(1).tolist(),
    }


def boruta_summary(x, y, jobs: int, selected: list[str], protocol: Protocol):
    from boruta import BorutaPy

    imp = impute.SimpleImputer(strategy="median")
    values, names = imp.fit_transform(x), imp.get_feature_names_out()
    forest = ensemble.RandomForestClassifier(n_estimators=50, n_jobs=jobs, random_state=SEED)
    boruta = BorutaPy(
        forest,
        n_estimators="auto",
        max_iter=50,
        two_step=False,
        early_stopping=False,
        random_state=SEED,
    )
    boruta.fit(values, np.asarray(y))
    confirmed = names[boruta.ranking_ == 1 if protocol.replay else boruta.support_].tolist()
    weak = names[boruta.support_weak_].tolist()
    rank2 = names[boruta.ranking_ == 2].tolist()
    tentative = rank2 if protocol.replay else weak
    rng = np.random.default_rng(SEED)
    order = rng.choice(len(names), min(166, len(names)), replace=False)
    shadows = np.column_stack([rng.permutation(values[:, column]) for column in order])
    display = ensemble.RandomForestClassifier(n_estimators=100, n_jobs=jobs, random_state=SEED)
    weights = display.fit(np.hstack([values, shadows]), np.asarray(y)).feature_importances_
    return {
        "confirmed": confirmed,
        "tentative": tentative,
        "support_weak": weak,
        "rank2": rank2,
        "tentative_rule": protocol.tentative_rule,
        "n_iter": int(len(boruta.importance_history_)),
        "iterations": int(len(boruta.importance_history_)),
        "n_confirmed": len(confirmed),
        "n_tentative": len(tentative),
        "n_intersect_lasso": len(set(confirmed) & set(selected)),
        "importance": dict(zip(names.tolist(), weights[: len(names)].tolist())),
        "shadow_max": float(weights[len(names) :].max()),
    }


def shap_summary(x, y, report, jobs: int, rng: np.random.Generator):
    import shap

    columns = report["lasso"]["selected"]
    imp = impute.SimpleImputer(strategy="median", add_indicator=True)
    values, names = imp.fit_transform(x[columns]), imp.get_feature_names_out().astype(str)
    candidates = sorted(
        (key for key in TREES if key in report["models"]),
        key=lambda key: -report["models"][key]["auroc"],
    )
    if report["mode"] == "nested" and "XGBoost" in candidates:
        candidates = ["XGBoost"]
    skipped = {}
    for key in candidates:
        model = estimators(jobs)[key].fit(values, y)
        indices = rng.choice(len(values), min(1500, len(values)), replace=False)
        sample = values[indices]
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(sample)
        except (ValueError, TypeError, NotImplementedError) as exc:
            skipped[key] = type(exc).__name__
            continue
        break
    else:
        raise ValueError(f"没有可用的树模型来计算 SHAP：{skipped}")
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    base = float(np.ravel(explainer.expected_value)[-1])
    if key == "XGBoost":
        target = model.predict(sample, output_margin=True)
        scale = "log_odds"
    elif key == "GBT":
        target = model.decision_function(sample)
        scale = "log_odds"
    else:
        target = model.predict_proba(sample)[:, 1]
        scale = "probability"
    reconstructed = base + shap_values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, target, rtol=1e-4, atol=2e-5)
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean = {str(names[j]): float(mean_abs[j]) for j in np.argsort(mean_abs)[::-1]}
    high = int(np.argmax(model.predict_proba(sample)[:, 1]))
    case = {
        "row": int(indices[high]),
        "pred": float(model.predict_proba(sample)[:, 1][high]),
        "true": int(y.iloc[indices[high]]),
        "top": {str(names[j]): float(shap_values[high, j]) for j in np.argsort(-np.abs(shap_values[high]))[:10]},
    }
    return {
        "model": key,
        "sample_size": len(indices),
        "alpha": report["lasso"]["alpha"],
        "selected": columns,
        "scale": scale,
        "base_value": base,
        "max_additivity_error": float(np.max(np.abs(reconstructed - target))),
        "skipped_models": skipped,
        "mean_abs_shap": mean,
        "shap_top": dict(list(mean.items())[:15]),
        "force_case": case,
        "cache": {
            "shap_values": np.asarray(shap_values, dtype=np.float64),
            "Xs": np.asarray(sample, dtype=np.float64),
            "feature_names": np.asarray(names, dtype=str),
            "expected_value": np.asarray(base, dtype=np.float64),
            "case_idx": np.asarray(high, dtype=np.int64),
        },
    }


def package_versions(names: list[str]) -> dict[str, str]:
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "未安装"
    return result


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = arguments(argv)
    runs_root = check_storage(args.out, args.allow_unprotected)
    source = args.data.resolve()
    if not source.is_file() or is_link(source) or source.stat().st_nlink != 1:
        raise ValueError(f"请把普通文件放在 data/charls.csv：{source}")
    frame = pd.read_csv(source, encoding="utf-8-sig")
    x, y_series, groups, flow = cohort(
        frame, baseline_score=not args.without_score, min_age=args.min_age
    )
    print("Sample flow:", flow, flush=True)
    if args.check_only:
        return

    started = datetime.now(timezone.utc)
    target = runs_root / started.strftime("%Y%m%dT%H%M%S%fZ")
    target.mkdir(parents=True, exist_ok=False)
    print("Local run:", target.name, flush=True)
    protocol = Protocol(args.mode)
    model_rng = np.random.default_rng(SEED)
    baseline_rng = np.random.default_rng(SEED)
    boruta_rng = np.random.default_rng(SEED)
    y = y_series.to_numpy(dtype=int)

    source_names = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost"]
    if args.explain:
        source_names.extend(["shap", "Boruta"])
    if not args.no_plots:
        source_names.extend(["matplotlib", "Pillow"])
    try:
        revision = git("rev-parse", "--verify", "HEAD")
        if git("status", "--porcelain"):
            revision += "-dirty"
    except (OSError, subprocess.CalledProcessError):
        revision = "unversioned"
    settings = {
        "mode": args.mode,
        "args": {
            key: (str(value.relative_to(ROOT)) if isinstance(value, Path) and value.is_relative_to(ROOT) else str(value))
            for key, value in vars(args).items()
        },
        "jobs": args.jobs,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(source_names),
        "threads": {name: os.getenv(name) for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "cpu_count": os.cpu_count(),
        "data_sha256": sha256_file(source),
        "sources_sha256": {
            "pipeline.py": sha256_file(ROOT / "pipeline.py"),
            "plots.py": sha256_file(ROOT / "plots.py"),
        },
        "seeds": {"model": SEED, "baseline": SEED, "boruta": SEED, "nested_shap": NESTED_SHAP_SEED},
        "revision": revision,
        "start": started.isoformat(),
        "finished": None,
    }

    oof, fold_id, folds = evaluate(x, y_series, groups, args)
    report, tables = performance(y, oof, groups.to_numpy(), args, baseline_rng, model_rng)
    report.update(
        {
            "mode": args.mode,
            "n": int(len(y)),
            "events": int(flow["events"]),
            "prev": float(y.mean()),
            "n_feat": int(x.shape[1]),
            "people": int(flow["people"]),
            "by_wave": flow["by_wave"],
            "use_baseline_cesd": not args.without_score,
            "min_age": args.min_age,
            "participant_draws": int(args.draws),
            "record_draws": int(args.record_draws if protocol.replay else 0),
            "threshold_rule": protocol.threshold_rule,
        }
    )
    report["lasso"] = full_lasso(x, y_series, folds, protocol)
    if "boruta" in args.explain:
        # Boruta 的随机排列固定独立于模型区间与 SHAP，保留该流以便审计。
        _ = boruta_rng
        report["boruta"] = boruta_summary(x, y_series, args.jobs, report["lasso"]["selected"], protocol)
    if "shap" in args.explain:
        shap_result = shap_summary(x, y_series, report, args.jobs, np.random.default_rng(protocol.shap_seed) if not protocol.replay else model_rng)
        report["shap"] = {key: value for key, value in shap_result.items() if key != "cache"}
        report["shap_model"] = shap_result["model"]
        report["shap_top"] = shap_result["shap_top"]
        report["shap_scale"] = shap_result["scale"]
        report["shap_n"] = shap_result["sample_size"]
        report["shap_base"] = shap_result["base_value"]
        report["force_case"] = shap_result["force_case"]

    settings["finished"] = datetime.now(timezone.utc).isoformat()
    results = {
        "settings": settings,
        "flow": flow,
        **report,
        "metrics": tables["metrics"],
        "intervals": tables["intervals"],
        "folds": folds,
        "decision_curves": tables["decision_curves"],
    }
    save_json(target / "results.json", results)
    best = report["best_model"]
    save_json(target / "points.json", {"y": y.tolist(), "p": oof[best].tolist(), "model": best})

    arrays = {"y": y, "fold_id": fold_id}
    arrays.update({f"oof_{key}": np.asarray(value, dtype=np.float64) for key, value in oof.items()})
    if "shap" in args.explain:
        arrays.update(report["shap"] and shap_result["cache"])
    np.savez_compressed(target / "plot_data.npz", **arrays)

    if not args.no_plots:
        os.environ.update(MPLCONFIGDIR=str(ROOT / ".mpl"), MPLBACKEND="Agg")
        from plots import render

        render(target, dashboard=not args.no_dashboard, allow_unprotected=args.allow_unprotected)
    print("Finished. Local results:", target.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
