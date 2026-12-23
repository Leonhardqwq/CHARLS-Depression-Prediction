"""CHARLS 三波筛查转阳分析。只在 runs/ 下保存群体汇总，按受访者分折、重抽样。

第 t 波定义暴露和阴性入组条件，第 t+1 波定义结局。每个符合条件的
人次是一项决策机会。风险差的方向为 A=1 减 A=0，政策收益取相反数。
"""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from pipeline import ROOT, SEED, check_storage, is_link, package_versions, sha256_file, save_json

FOLDS = 5
CLIP = (0.025, 0.975)
CAPACITY = np.arange(1, 6) / 10
TARGETS = ("no_pain", "no_iadl")
MAIN = (*TARGETS, "any_social")
EXPOSURES = (*MAIN, "group_exercise")
METHODS = ("Crude RD", "Outcome Regression", "PSM", "Stabilized IPW", "Overlap Weighting",
           "Cross-fitted AIPW-LR", "Cross-fitted AIPW-XGB")
WEIGHTS = ("Unweighted", "Stabilized IPW", "Overlap Weighting", "PSM")
RULES = ("Random", "Risk-based Targeting", "Uplift-Ridge", "Uplift-XGB")
PAIN = [f"da042s{i}" for i in range(1, 16)]
ACT = [f"act_{i}" for i in range(1, 9)]
HISTORY = (
    "cesd10 srh satlife adlab_c iadl chronic arthre digeste hibpe diabe hearte lunge stroke "
    "kidneye livere sleep hospital doctor fall_down hear eyesight_distance marry rural retire "
    "ins pension total_cognition hhcperc"
).split()
PREV = ["prev_" + k for k in HISTORY + ["any_social", "social_cnt", "any_pain", "pain_cnt", "no_iadl"]]
FEATURES = PREV + ["t_age", "t_gender", "t_edu", "wave_3", "wave_4"]
GROUPS = {"risk_tertile": ("Low", "Mid", "High"), "rural": ("Rural = 0", "Rural = 1"),
          "gender": ("Gender = 0", "Gender = 1"), "age_group": ("45–59", "60–69", "70+")}
TRIALS = {
    "pain_relief": ("no_pain", "prev_any_pain", 1),
    "social_initiation": ("any_social", "prev_any_social", 0),
    "iadl_maintenance": ("no_iadl", "prev_no_iadl", 1),
    "iadl_recovery": ("no_iadl", "prev_no_iadl", 0),
}
TREE = dict(learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, min_child_weight=10,
            tree_method="hist", random_state=SEED)
CLASSIFIER = dict(n_estimators=220, max_depth=3, reg_lambda=5.0)
REGRESSOR = dict(n_estimators=180, max_depth=2, reg_lambda=8.0)
RIDGE_ALPHA = 5.0
BINS = np.linspace(0, 1, 31)
Z = norm.ppf(.975)


def cohort(source):
    """只导入白名单。缺答的多选模块不算作无疼痛或无社交。"""
    key = ["ID", "wave"]
    columns = key + ["age", "gender", "edu"] + HISTORY + PAIN + ACT
    d = pd.read_csv(source, usecols=columns, dtype={"ID": "string"})
    if d[key].isna().any().any() or d.duplicated(key).any() or not d.wave.isin(range(1, 6)).all():
        raise ValueError("ID and wave must uniquely identify each interview in waves 1–5")
    d["sleep"] = d.sleep.where(d.sleep.between(0, 24))
    for col, limit in [("cesd10", 30), ("iadl", 5)] + [(v, 1) for v in PAIN + ACT + ["rural", "gender"]]:
        if not d[col].dropna().isin(range(limit + 1)).all():
            raise ValueError(f"Unexpected coding in {col}")
    if not d.edu.dropna().isin([1, 2, 3, 4]).all():
        raise ValueError("Check education codes")
    for name, items in (("pain", PAIN), ("social", ACT)):
        count = d[items].sum(axis=1, min_count=len(items))
        d[name + "_cnt"] = count
        d["any_" + name] = count.gt(0).astype(float).where(count.notna())
    d["no_pain"] = 1 - d.any_pain
    d["no_iadl"] = d.iadl.eq(0).astype(float).where(d.iadl.notna())
    d["group_exercise"] = d.act_4
    prior = d[key + [v.removeprefix("prev_") for v in PREV]].copy()
    prior.columns = key + PREV
    prior["wave"] += 1
    current = d[key + ["cesd10", "srh", "age", "gender", "edu", *EXPOSURES]]
    following = d[key].assign(wave=d.wave - 1, Yscore=d.cesd10)
    triples = current.merge(prior, on=key, validate="1:1").merge(following, on=key, validate="1:1")
    complete = triples.dropna(subset=["prev_cesd10", "cesd10", "Yscore"])
    negative = complete.loc[complete.cesd10 < 10]
    s = negative.loc[negative.age >= 45].reset_index(drop=True)
    s = s.rename(columns={c: "t_" + c for c in ["age", "gender", "edu", "cesd10", "srh"]})
    s["Y"] = (s.pop("Yscore") >= 10).astype(int)
    s["wave_3"], s["wave_4"] = s.wave.eq(3).astype(int), s.wave.eq(4).astype(int)
    if s[["t_gender", "prev_rural"]].isna().any().any() or not s.wave.isin([2, 3, 4]).all():
        raise ValueError("Check subgroup coverage or timing")
    flow = dict(total_interviews=len(d), continuous_three_wave_rows=len(triples),
                scores_complete=len(complete), scored_and_baseline_negative=len(negative),
                age45_final_rows=len(s), age45_final_people=s.ID.nunique(),
                events=int(s.Y.sum()), event_rate=float(s.Y.mean()),
                by_t_wave={str(w): dict(n=len(v), people=v.ID.nunique(), events=int(v.Y.sum()),
                                       rate=float(v.Y.mean())) for w, v in s.groupby("wave")})
    for data, column in [(d, "gender"), (d, "rural"), (s, "t_gender"), (s, "prev_rural")]:
        flow[column + "_counts"] = {str(k): int(data[column].eq(k).sum()) for k in (0, 1)}
        flow[column + "_counts"]["unobserved"] = int(data[column].isna().sum())
    return s, flow


def fold_ids(y, ids):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    f = np.full(len(y), -1)
    for k, (train, test) in enumerate(cv.split(np.zeros(len(y)), y, groups=ids)):
        if np.intersect1d(ids[train], ids[test]).size:
            raise ValueError("Participant crosses folds")
        f[test] = k
    if np.any(f < 0):
        raise ValueError("Incomplete validation folds")
    return f


def folds(f):
    for k in range(FOLDS):
        yield np.flatnonzero(f != k), np.flatnonzero(f == k)


def design(x, tr, va):
    fill = SimpleImputer(strategy="median")
    train = fill.fit_transform(x[tr])
    if train.shape[1] != x.shape[1]:
        raise ValueError("All-missing training variable")
    return train, fill.transform(x[va])


def logistic(train, y, test):
    scale = StandardScaler()
    model = LogisticRegression(solver="lbfgs", max_iter=1000, tol=1e-6, random_state=SEED)
    return model.fit(scale.fit_transform(train), y).predict_proba(scale.transform(test))[:, 1]


def xgb_probability(train, y, test, jobs):
    model = XGBClassifier(**TREE, **CLASSIFIER, n_jobs=jobs, eval_metric="logloss")
    return model.fit(train, y).predict_proba(test)[:, 1]


def cluster_draws(ids, draws, seed):
    """每次抽取同样多个受访者，返回各行的重数，同一个人各波重数一致。"""
    unique, index = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        yield np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))[index]


def prediction(x, y, ids, f, args):
    risk = np.empty((2, len(y)))
    band = np.empty(len(y), int)
    cutpoints = []
    for tr, va in folds(f):
        train, test = design(x, tr, va)
        risk[0, va] = logistic(train, y[tr], test)
        risk[1, va] = xgb_probability(train, y[tr], test, args.jobs)
        # 在验证折内确定分位点，不用其他折受该折结局影响的预测值定界。
        cuts = np.quantile(risk[1, va], [1/3, 2/3])
        band[va] = np.searchsorted(cuts, risk[1, va])
        cutpoints.append(cuts.tolist())

    def metrics(weight=None):
        return [[fn(y, p, sample_weight=weight) for fn in
                 (roc_auc_score, average_precision_score, brier_score_loss)] for p in risk]

    boot = [metrics(w) for w in cluster_draws(ids, args.draws, SEED + 7)]
    ci = np.quantile(boot, [.025, .975], axis=0)
    keys = ["auroc", "ap", "brier"]
    out = {}
    for j, values in enumerate(metrics()):
        out[("LR", "XGBoost")[j]] = dict(zip(keys, values), ci95=dict(zip(keys, ci[:, j].T.tolist())))
    out["risk_tertiles"] = dict(model="XGBoost", cutpoints_by_fold=cutpoints,
                                counts=dict(zip(GROUPS["risk_tertile"], np.bincount(band).tolist())))
    return out, risk[1], band


def cluster_var(contrib, ids):
    """输入为已除以样本量的线性化贡献。先在同一受访者内求和。"""
    sums = np.bincount(ids, weights=contrib)
    g = np.unique(ids).size
    return float(sums @ sums * g / (g - 1))


def interval(theta, se, **info):
    return dict(estimate=float(theta), se=float(se), ci_low=float(theta - Z*se),
                ci_high=float(theta + Z*se), **info)


def avg(values, ids):
    mean = values.mean()
    return interval(mean, np.sqrt(cluster_var((values - mean) / len(values), ids)),
                    n=len(values), people=np.unique(ids).size)


def contrast(theta, score, ids):
    se = np.sqrt(cluster_var(score, ids))
    return interval(theta, se, p=float(2 * norm.sf(abs(theta) / se)) if se else None)


def arm_predictions(train, a, y, test, predict):
    return np.array([predict(train[a == k], y[a == k], test) for k in (0, 1)])


def nuisance(x, a, y, f, jobs, nonlinear=False):
    """所有模型仅用训练折拟合。验证折填补后的同一份矩阵也用于四套 SMD。"""
    oof = np.empty((3, len(y)))
    filled = np.empty_like(x)
    predict = (lambda u, v, w: xgb_probability(u, v, w, jobs)) if nonlinear else logistic
    for tr, va in folds(f):
        train, test = design(x, tr, va)
        filled[va] = test
        oof[0, va] = predict(train, a[tr], test)
        oof[1:, va] = arm_predictions(train, a[tr], y[tr], test, predict)
    ps, m0, m1 = oof
    ps_clipped = np.clip(ps, *CLIP)
    u1 = m1 + a * (y - m1) / ps_clipped
    u0 = m0 + (1 - a) * (y - m0) / (1 - ps_clipped)
    return dict(ps=ps, clipped=ps_clipped, filled=filled, regression=m1-m0,
                u1=u1, u0=u0, psi=u1-u0, clip_rate=float(np.mean(ps != ps_clipped)))


def g_computation(x, a, y, ids, f, point, args):
    """同一人抽中多次时仍留在同一折。每个重抽样内重拟合填补、缩放和两臂 LR。"""
    splits = list(folds(f))

    def refit(weight):
        total = 0.
        for train, test in splits:
            tr = np.repeat(train, weight[train])
            va = np.repeat(test, weight[test])
            u, v = design(x, tr, va)
            m0, m1 = arm_predictions(u, a[tr], y[tr], v, logistic)
            total += (m1 - m0).sum()
        return total / weight.sum()

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        estimates = list(pool.map(refit, cluster_draws(ids, args.g_draws, SEED + 11)))
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(estimand="ATE", estimate=float(point.mean()), se=float(np.std(estimates, ddof=1)),
                ci_low=float(lo), ci_high=float(hi), refit_draws=len(estimates))


def weighted_rd(a, y, ids, w, estimand):
    """两臂分别归一化的 Hájek 差。聚类区间条件于折外权重。"""
    plus, minus = w * a, w * (1-a)
    plus, minus = plus / plus.sum(), minus / minus.sum()
    m1, m0 = plus @ y, minus @ y
    score = plus * (y - m1) - minus * (y - m0)
    return interval(m1-m0, np.sqrt(cluster_var(score, ids)), estimand=estimand,
                    mu1=float(m1), mu0=float(m0), ess1=float(1/(plus@plus)), ess0=float(1/(minus@minus)))


def match(a, y, ids, ps):
    """打乱少数臂，逐个在剩余异人中找卡钳内最近邻。行不放回。"""
    z = logit(np.clip(ps, 1e-12, 1-1e-12))
    caliper = 0.2 * z.std(ddof=1)
    minority = int(a.mean() <= .5)
    focal = np.random.default_rng(SEED).permutation(np.flatnonzero(a == minority))
    pool = sorted((z[i], i) for i in np.flatnonzero(a != minority))
    pairs = []
    for i in focal:
        pos = bisect_left(pool, (z[i], -1))
        candidates = []
        for j, step in ((pos - 1, -1), (pos, 1)):
            while 0 <= j < len(pool) and ids[pool[j][1]] == ids[i]:
                j += step
            if 0 <= j < len(pool):
                candidates.append((abs(pool[j][0] - z[i]), j))
        if candidates and min(candidates)[0] <= caliper:
            other = pool.pop(min(candidates)[1])[1]
            pairs.append((i, other) if minority else (other, i))
    if not pairs:
        raise ValueError("No pairs in the propensity caliper")
    i, j = np.array(pairs).T
    n = len(i)
    u, v = (y[i] - y[i].mean()) / n, -(y[j] - y[j].mean()) / n
    # 固定匹配的双向聚类方差：人 + 匹配对 − 交集。排除同人匹配后交集为单条记录。
    rows = np.r_[i, j]
    person_var = cluster_var(np.r_[u, v], ids[rows])
    pair_var = (u+v) @ (u+v) * n / (n-1)
    row_var = (u@u + v@v) * 2*n / (2*n-1)
    se = np.sqrt(person_var + pair_var - row_var)
    est = interval((y[i]-y[j]).mean(), se, estimand="ATT" if minority else "ATC",
                   pairs=n, people=np.unique(ids[rows]).size, match_rate=n/len(focal),
                   caliper=float(caliper), focal_arm=minority)
    return est, np.bincount(rows, minlength=len(a)).astype(float)


def balance(x, a, weights):
    # 固定分母为原始两臂合并标准差，匹配只改变行权重，不重新填补或改变尺度。
    sd = np.sqrt((x[a == 0].var(axis=0, ddof=1) + x[a == 1].var(axis=0, ddof=1)) / 2)
    results = {}
    for name, w in zip(WEIGHTS, weights):
        diff = np.average(x, axis=0, weights=w*a) - np.average(x, axis=0, weights=w*(1-a))
        smd = np.abs(np.divide(diff, sd, out=np.zeros_like(sd), where=sd > 0))
        flags = [FEATURES[j] for j in np.flatnonzero(smd >= .1)]
        results[name] = dict(abs_smd=smd.tolist(), maximum=float(smd.max()),
                             worst=FEATURES[smd.argmax()], count_ge_0_1=len(flags), flagged=flags)
    return results


def overlap(a, fit):
    ps = fit["ps"]
    return dict(clip_rate=fit["clip_rate"], clipped_n=int(np.sum(ps != fit["clipped"])),
                arm_counts=np.bincount(a).tolist(),
                quantiles_by_arm=[np.quantile(ps[a == k], [.01, .5, .99]).tolist() for k in (0, 1)],
                density=[np.histogram(ps[a == k], BINS, density=True)[0].tolist() for k in (0, 1)])


def aipw_summary(fit, ids):
    result = avg(fit["psi"], ids)
    rd = result["estimate"]
    significant = result["ci_high"] < 0 or result["ci_low"] > 0
    return dict(result, estimand="ATE", clip_rate=fit["clip_rate"],
                nnt=-1 / rd if significant and rd < 0 else None,
                nnh=1 / rd if significant and rd > 0 else None)


def e_value(fit, ids):
    u1, u0 = fit["u1"], fit["u0"]
    m1, m0 = u1.mean(), u0.mean()
    if not (0 < m1 < 1 and 0 < m0 < 1):
        raise ValueError("RR requires valid standardized risks")
    rr = m1 / m0
    se = np.sqrt(cluster_var((u1/m1 - u0/m0)/len(ids), ids))
    lo, hi = rr * np.exp(np.array([-Z, Z]) * se)

    def ev(r):
        v = max(r, 1/r)
        return float(v + np.sqrt(v * (v-1)))

    return dict(mu1=float(m1), mu0=float(m0), rr=float(rr), rr_ci=[float(lo), float(hi)],
                e_value_point=ev(rr), e_value_ci_boundary=ev(np.clip(1., lo, hi)))


def dr_learner(x, a, y, ids, f, jobs):
    """外层留出整人。训练标签在剩余受访者中重新分组交叉拟合，绝不切片全局伪结果。"""
    tau = {"Ridge": np.empty(len(a)), "XGB": np.empty(len(a))}
    for tr, va in folds(f):
        inner = fold_ids(y[tr], ids[tr])
        label = nuisance(x[tr], a[tr], y[tr], inner, jobs)["psi"]
        train, test = design(x, tr, va)
        scale = StandardScaler().fit(train)
        ridge = Ridge(alpha=RIDGE_ALPHA).fit(scale.transform(train), label)
        tau["Ridge"][va] = ridge.predict(scale.transform(test))
        tree = XGBRegressor(**TREE, **REGRESSOR, n_jobs=jobs)
        tau["XGB"][va] = tree.fit(train, label).predict(test)
    return tau


def blp(psi, tau, ids):
    """含截距的折外最佳线性投影，检验斜率为零。"""
    z = tau - tau.mean()
    slope = z @ psi / (z @ z)
    residual = psi - psi.mean() - slope*z
    return contrast(slope, z*residual / (z@z), ids)


def subgroups(s, ids, psi, band):
    groups = dict(risk_tertile=band, rural=s.prev_rural.to_numpy(int), gender=s.t_gender.to_numpy(int),
                  age_group=np.searchsorted([60, 70], s.t_age, side="right"))
    out = {}
    for key, code in groups.items():
        labels = GROUPS[key]
        rows = {label: avg(psi[code == k], ids[code == k]) for k, label in enumerate(labels)}
        first, last = labels[0], labels[-1]
        diff = rows[last]["estimate"] - rows[first]["estimate"]
        influence = np.zeros(len(psi))
        for k, sign in ((0, -1), (len(labels)-1, 1)):
            mask = code == k
            influence[mask] = sign * (psi[mask] - psi[mask].mean()) / mask.sum()
        out[key] = dict(groups=rows, contrast=f"{last} minus {first}", test=contrast(diff, influence, ids))
    return out


def quadrant(s, ids, risk, band, psi):
    """分组只使用预设特征和折外风险，收益仅在分组完成后求均值。"""
    rows = []
    for b, r, g in product(range(3), range(2), range(2)):
        mask = (band == b) & (s.prev_rural.to_numpy() == r) & (s.t_gender.to_numpy() == g)
        if np.unique(ids[mask]).size < 50:
            raise ValueError("Small cell in the predefined matrix")
        result = avg(-100 * psi[mask], ids[mask])
        rows.append(dict(risk_tertile=GROUPS["risk_tertile"][b], rural=r, gender=g,
                         mean_risk_pct=float(100*risk[mask].mean()), prevented_per_100=result.pop("estimate"),
                         **result))
    if sum(cell["n"] for cell in rows) != len(s):
        raise ValueError("Non-exhaustive subgroups")
    return rows


def policy(psi, ids, risk, tau, f, draws):
    """在各验证折内排序，临界分值并列者等概率入选。整人配对重抽样，重新计算容量切点。"""
    benefit = -100 * psi
    scores = [risk, -tau["Ridge"], -tau["XGB"]]
    rankings = []
    for _, va in folds(f):
        for j, score in enumerate(scores, start=1):
            order = va[np.argsort(-score[va], kind="stable")]
            start = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
            rankings.append((j, order, start))

    def values(w):
        totals = np.zeros((len(RULES), len(CAPACITY)))
        totals[0] = np.average(benefit, weights=w)
        for j, order, start in rankings:
            counts = np.add.reduceat(w[order], start)
            gains = np.add.reduceat(w[order] * benefit[order], start)
            cum = np.cumsum(counts)
            # 插值对应在名额边界对同分者按剩余名额比例加权，不使用结局破平局。
            totals[j] += np.interp(CAPACITY*cum[-1], np.r_[0, cum], np.r_[0, np.cumsum(gains)])
        totals[1:] /= w.sum() * CAPACITY
        return totals

    point = values(np.ones(len(ids)))
    boot = np.array([values(w) for w in cluster_draws(ids, draws, SEED + 31)])
    random = avg(benefit, ids)
    curves = {}
    for j, key in enumerate(RULES):
        lo, hi = np.quantile(boot[:, j], [.025, .975], axis=0)
        if j == 0:
            lo[:], hi[:] = random["ci_low"], random["ci_high"]
        curves[key] = [dict(capacity=c, prevented_per_100=p, ci_low=l, ci_high=h,
                            population_risk_reduction=c*p/100, population_ci_low=c*l/100,
                            population_ci_high=c*h/100) for c, p, l, h in zip(CAPACITY, point[j], lo, hi)]
    diffs = {}
    for j, k in ((1, 0), (2, 0), (3, 0), (1, 2), (1, 3)):
        lo, hi = np.quantile(boot[:, j]-boot[:, k], [.025, .975], axis=0)
        diffs[f"{RULES[j]} minus {RULES[k]}"] = [
            dict(capacity=c, estimate=p, ci_low=l, ci_high=h)
            for c, p, l, h in zip(CAPACITY, point[j]-point[k], lo, hi)]
    return curves, diffs


def estimate(name, s, x, f, risk, band, args):
    valid = s[name].notna().to_numpy()
    sub = s.loc[valid]
    x, f, risk, band = x[valid], f[valid], risk[valid], band[valid]
    a, y, ids = sub[name].to_numpy(int), sub.Y.to_numpy(int), sub.IDcode.to_numpy()
    lr = nuisance(x, a, y, f, args.jobs)
    tree = nuisance(x, a, y, f, args.jobs, nonlinear=True)
    e, ps_clipped = lr["ps"], lr["clipped"]
    ipw = np.where(a == 1, a.mean() / ps_clipped, (1 - a.mean()) / (1 - ps_clipped))
    ow = np.where(a == 1, 1 - e, e)
    match_est, matched = match(a, y, ids, e)
    w = [np.ones(len(a)), ipw, ow, matched]
    bal = balance(lr["filled"], a, w)
    print(f"{name}: {len(sub)} rows, {args.g_draws} grouped G-computation refits", flush=True)
    results = {
        "Crude RD": weighted_rd(a, y, ids, w[0], "Unadjusted"),
        "Outcome Regression": g_computation(x, a, y, ids, f, lr["regression"], args),
        "PSM": match_est,
        "Stabilized IPW": weighted_rd(a, y, ids, ipw, "ATE"),
        "Overlap Weighting": weighted_rd(a, y, ids, ow, "ATO"),
        "Cross-fitted AIPW-LR": aipw_summary(lr, ids),
        "Cross-fitted AIPW-XGB": aipw_summary(tree, ids),
        "balance": bal, "overlap": overlap(a, lr), "e_value": e_value(lr, ids),
        "target_population": dict(n=len(sub), people=np.unique(ids).size, unobserved=len(s)-len(sub),
                                  events=int(y.sum()), n1=int(a.sum()), n0=int((1-a).sum())),
    }
    psi = lr["psi"]
    tau = dr_learner(x, a, y, ids, f, args.jobs)
    results["blp"] = {k: blp(psi, v, ids) for k, v in tau.items()}
    results["cate"] = subgroups(sub, ids, psi, band)
    if name in TARGETS:
        results["policy"], results["policy_differences"] = policy(psi, ids, risk, tau, f, args.draws)
        results["group_bin_matrix"] = quadrant(sub, ids, risk, band, psi)
    return results


def sensitivities(s, x, f, jobs):
    def refit(name, condition, current=False):
        mask = (condition & s[name].notna()).to_numpy()
        a = s.loc[mask, name].to_numpy(int)
        if min(np.bincount(a, minlength=2)) < 50:
            raise ValueError("Too few observations for sensitivity analysis")
        xx = x[mask]
        if current:
            xx = np.column_stack((xx, s.loc[mask, ["t_cesd10", "t_srh"]].to_numpy()))
        fit = nuisance(xx, a, s.Y.to_numpy(int)[mask], f[mask], jobs)
        return dict(aipw_summary(fit, s.IDcode.to_numpy()[mask]), exposure=name, overlap=overlap(a, fit))

    trials = {k: refit(name, s[col].eq(v)) for k, (name, col, v) in TRIALS.items()}
    current = {k: refit(k, s.wave.notna(), True) for k in MAIN}
    waves = {"early_t2_t3": s.wave.isin([2, 3]), "pandemic_t4": s.wave.eq(4)}
    periods = {period: {k: refit(k, mask) for k in MAIN} for period, mask in waves.items()}
    return trials, dict(overcontrol_current_symptoms=current, wave_split=periods)


def plot_arrays(exposures, trials, sens):
    """NPZ 只含数值汇总。轴顺序见 JSON 和各常量，风险差保留比例，作图再换算百分点。"""
    def ci(row, key="estimate"):
        return [row[key], row["ci_low"], row["ci_high"]]

    def ev(row):
        e = row["e_value"]
        return [e["e_value_point"], e["e_value_ci_boundary"], e["rr"], *e["rr_ci"], e["mu1"], e["mu0"]]

    def cell(row):
        return [row["mean_risk_pct"], *ci(row, "prevented_per_100"), row["n"], row["people"]]

    main, targets = [exposures[k] for k in MAIN], [exposures[k] for k in TARGETS]
    data = dict(
        balance=[[r["balance"][w]["abs_smd"] for w in WEIGHTS] for r in main],
        overlap_bins=BINS, overlap_density=[r["overlap"]["density"] for r in main],
        estimators=[[ci(exposures[k][m]) for m in METHODS] for k in EXPOSURES],
        cate=[[ci(r["cate"][g]["groups"][v]) for g in GROUPS for v in GROUPS[g]] for r in targets],
        capacities=CAPACITY,
        policy=[[[ci(p, "prevented_per_100") for p in r["policy"][k]] for k in RULES] for r in targets],
        quadrant=[[cell(row) for row in r["group_bin_matrix"]] for r in targets],
        target_trial_emulation=[ci(trials[k]) for k in TRIALS],
        overcontrol_current_symptoms=[ci(sens["overcontrol_current_symptoms"][k]) for k in MAIN],
        e_value=[ev(exposures[k]) for k in EXPOSURES],
    )
    for key, estimates in sens["wave_split"].items():
        data[key] = [ci(estimates[k]) for k in MAIN]
    arrays = {key: np.asarray(values, dtype=float) for key, values in data.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite aggregate")
    return arrays


def audit(args, f, ids, now):
    return dict(
        data_path="data/charls.csv", data_sha256=sha256_file(ROOT / "data/charls.csv"),
        labels_sha256=sha256_file(ROOT / "data/labels.csv"),
        sources_sha256={name: sha256_file(ROOT / name) for name in ("causal_pipeline.py", "pipeline.py")},
        started_utc=now.isoformat(), python=platform.python_version(),
        packages=package_versions(["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib", "Pillow"]),
        threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        seed=SEED, draws=args.draws, g_draws=args.g_draws, jobs=args.jobs,
        bootstrap_seeds=dict(metrics=SEED+7, g_computation=SEED+11, policy=SEED+31),
        folds=[dict(rows=len(te), people=np.unique(ids[te]).size,
                    shared_people=np.intersect1d(ids[tr], ids[te]).size) for tr, te in folds(f)],
        design="StratifiedGroupKFold by participant, 5 outer folds; DR labels refit in 5 inner folds.",
        risk_sets="Wave t screening negative, age >=45. Decision unit: eligible person-wave.",
        strict_pre_features=FEATURES, education="Ordinal 1–4", wave_reference=2,
        labels="Codebook does not map binary codes. Rural is previous residence, Gender is current gender.",
        imputation="Training-fold median. SMD uses identical OOF imputations and original pooled SD.",
        ps_clip=CLIP, weighting="Clipped PS for IPW and AIPW; raw OOF PS for OW and logit matching.",
        matching="Random focal order, 0.2 sample SD logit, no replacement, distinct participants per pair.",
        inference="Cluster by participant. PSM also clusters on pairs. IPW/OW conditional on OOF weights.",
        bootstrap="G-computation refits both arms in each fold. Metrics and policies resample fixed OOF scores.",
        policy="Top fraction within each test fold, fractional boundary ties. Paired ID bootstrap reranks.",
        interpretation="Pointwise 95% CIs. Observational contrasts, not demonstrated program effects.",
        xgb=dict(common=TREE, classifier=CLASSIFIER, regressor=REGRESSOR), ridge_alpha=RIDGE_ALPHA,
        axes=dict(exposures=EXPOSURES, methods=METHODS, weights=WEIGHTS, targets=TARGETS, rules=RULES,
                  arms=[0, 1], trial_order=list(TRIALS), groups=GROUPS, interval=["estimate", "low", "high"],
                  e_value=["point", "near_null", "RR", "RR_low", "RR_high", "mu1", "mu0"],
                  quadrant=["mean_risk_pct", "prevented_per_100", "ci_low", "ci_high", "n", "people"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=1000, help="OOF metrics and paired policy bootstrap")
    parser.add_argument("--g-draws", type=int, default=300, help="Cluster bootstrap with logistic refits")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-unprotected", action="store_true")
    args = parser.parse_args()
    if min(args.draws, args.g_draws) < 200 or args.jobs < 1:
        parser.error("Require >=200 resamples and >=1 worker")
    start, now = perf_counter(), datetime.now(timezone.utc)
    root = check_storage(ROOT / "runs", args.allow_unprotected)
    for path in [ROOT / "data" / name for name in ("charls.csv", "labels.csv")]:
        if is_link(path) or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Expected regular local input files")
    s, flow = cohort(ROOT / "data/charls.csv")
    print(json.dumps(flow), flush=True)
    ids = pd.factorize(s.pop("ID"), sort=True)[0]
    s["IDcode"] = ids
    x, y = s[FEATURES].to_numpy(float), s.Y.to_numpy(int)
    f = fold_ids(y, ids)
    if args.check_only:
        return
    meta = audit(args, f, ids, now)
    pred, risk, band = prediction(x, y, ids, f, args)
    results = {k: estimate(k, s, x, f, risk, band, args) for k in EXPOSURES}
    trials, sens = sensitivities(s, x, f, args.jobs)
    arrays = plot_arrays(results, trials, sens)
    report = dict(audit=meta, flow=flow, prediction_base=pred, exposures=results,
                  target_trial_emulation=trials, sensitivity=sens)
    json.dumps(report, allow_nan=False)
    target = root / now.strftime("causal_%Y%m%dT%H%M%S%fZ")
    target.mkdir(parents=True, exist_ok=False)
    npz = target / "causal_plot_data.npz"
    np.savez_compressed(npz, allow_pickle=False, **arrays)
    meta.update(plot_data_sha256=sha256_file(npz), finished_utc=datetime.now(timezone.utc).isoformat(),
                seconds=perf_counter()-start)
    save_json(target / "causal_results.json", report)
    print(f"Run: runs/{target.name}  Pipeline: {perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
