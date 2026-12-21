"""core/solver.py - budget allocation by LP (HiGHS) with automatic MILP.

This is Operations Research (linear / mixed-integer programming), not machine learning.

Model
-----
One variable x[i] >= 0 (tenge) per saturation tier row i, 0 <= x[i] <= cap_kzt[i].
Objective: maximise  sum_i eff_slope[i] * x[i]   with
    eff_slope[i] = (1000 / unit_cost_kzt[i]) * attention_factor[i]
(attention-weighted contacts per 1 tenge, valid for CPM-like prices).

Constraints
-----------
* budget:         sum_i x[i] <= net_media_budget
* channel share:  sum_{i in channel} x[i] <= max_channel_share * net_media_budget
* segments (seg_mins), two interpretations selected by seg_mins_kind:
    "share"    : the segment must receive at least seg_mins[s] (0..1) of all effective contacts
                 (same meaning as in core/validator.py);  linear form
                 sum_i (m_s - seg_s[i]) * eff_slope[i] * x[i] <= 0
    "contacts" : the segment must receive at least seg_mins[s] effective contacts in absolute terms;
                 sum_i seg_s[i] * eff_slope[i] * x[i] >= m_s

MILP (switched on automatically when the table needs it, or by force_mode="milp")
--------------------------------------------------------------------------------
* min_spend_c > 0: binary y_c,   min_spend_c * y_c <= sum_k x[c,k] <= sum_k cap[c,k] * y_c
* step_size_c > 0: integer n_c,  sum_k x[c,k] = step_size_c * n_c
* non-concave tiers (volume discount): binary f[c,k] ("tier k is full"):
      x[c,k] >= cap[c,k] * f[c,k],   x[c,k+1] <= cap[c,k+1] * f[c,k]
  so tier k+1 can only be used after tier k is filled up to its cap.

Units: CPM and PACKAGE rows (the latter carry a CPM-equivalent) are optimised together.
CPC / CPL rows cannot be converted to contacts without CTR / conversion-rate data, so those
channels are excluded with an explicit warning instead of being mixed in silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

SUPPORTED_COST_TYPES = {"CPM", "PACKAGE"}
UNSUPPORTED_COST_TYPES = {"CPC", "CPL"}
SLOPE_REL_EPS = 1e-9
BIND_REL_TOL = 1e-6
MILP_TIME_LIMIT_S = 60.0


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def _tol(v: float) -> float:
    return 1e-6 * max(1.0, abs(float(v)))


@dataclass
class _Problem:
    df: pd.DataFrame
    seg_cols: List[str]
    n: int
    slope: np.ndarray
    cap: np.ndarray
    unit: np.ndarray
    seg: np.ndarray
    channels: List[str]
    ch_names: List[str]
    ch_rows: List[np.ndarray]
    min_spend: np.ndarray
    step: np.ndarray
    nonconcave: np.ndarray
    warnings: List[str]


@dataclass
class _Row:
    name: str
    category: str
    key: Any
    coef: np.ndarray
    lb: float
    ub: float


@dataclass
class _Model:
    c: np.ndarray
    rows: List[_Row]
    lb: np.ndarray
    ub: np.ndarray
    integrality: np.ndarray
    nvar: int
    y_idx: Dict[int, int]
    s_idx: Dict[int, int]
    f_idx: Dict[Tuple[int, int], int]
    b_idx: Optional[int]


# --------------------------------------------------------------------------------------
# Problem preparation
# --------------------------------------------------------------------------------------

def _prepare(df_clean: pd.DataFrame, segment_cols: Optional[List[str]]) -> Tuple[Optional[_Problem], Optional[str]]:
    warnings: List[str] = []
    if not isinstance(df_clean, pd.DataFrame) or df_clean.empty:
        return None, "Таблица каналов пуста."

    d = df_clean.copy()
    d.columns = [str(c).strip() for c in d.columns]
    required = ["channel_id", "tier", "cap_kzt", "unit_cost_kzt", "attention_factor"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        return None, "В таблице каналов нет обязательных колонок: " + ", ".join(missing) + "."
    if "channel" not in d.columns:
        d["channel"] = d["channel_id"]
    if "cost_type" not in d.columns:
        d["cost_type"] = "CPM"
    for col in ("min_spend_kzt", "step_size_kzt"):
        if col not in d.columns:
            d[col] = 0.0

    seg_cols = [str(c) for c in (segment_cols or [])]
    absent = [c for c in seg_cols if c not in d.columns]
    if absent:
        return None, "В таблице нет колонок сегментов: " + ", ".join(absent) + "."

    numeric = ["tier", "cap_kzt", "unit_cost_kzt", "attention_factor", "min_spend_kzt", "step_size_kzt"] + seg_cols
    for col in numeric:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    bad_cols = [c for c in numeric if not np.isfinite(d[c].to_numpy(dtype=float)).all()]
    if bad_cols:
        return None, "Пустые или нечисловые значения в колонках: " + ", ".join(bad_cols) + "."

    d["cost_type"] = d["cost_type"].astype(str).str.strip().str.upper()
    unknown = sorted(set(d["cost_type"]) - SUPPORTED_COST_TYPES - UNSUPPORTED_COST_TYPES)
    if unknown:
        return None, "Неизвестный cost_type: " + ", ".join(unknown) + " (ожидается CPM, CPC, CPL или PACKAGE)."

    excluded = list(dict.fromkeys(d.loc[d["cost_type"].isin(UNSUPPORTED_COST_TYPES), "channel_id"]))
    for cid in excluded:
        row = d.loc[d["channel_id"] == cid].iloc[0]
        warnings.append(
            f"Канал «{row['channel']}» исключён из оптимизации: цена задана в {row['cost_type']}, а целевая метрика — "
            "эффективные контакты (CPM). CPC/CPL нельзя пересчитать в контакты без CTR и конверсии, "
            "поэтому разные единицы не смешиваются молча."
        )
    d = d.loc[~d["channel_id"].isin(excluded)]
    if d.empty:
        return None, "После исключения каналов с CPC/CPL не осталось ни одной CPM-строки."

    if (d["cost_type"] == "PACKAGE").any():
        names = list(dict.fromkeys(d.loc[d["cost_type"] == "PACKAGE", "channel"]))
        warnings.append("Ставки PACKAGE-каналов трактуются как CPM-эквиваленты (обычно user_input, зависят от КП "
                        "оператора): " + "; ".join(names) + ".")

    if (d["unit_cost_kzt"] <= 0).any() or (d["attention_factor"] <= 0).any():
        return None, "unit_cost_kzt и attention_factor должны быть строго положительными."
    if (d["cap_kzt"] < 0).any() or (d["min_spend_kzt"] < 0).any() or (d["step_size_kzt"] < 0).any():
        return None, "cap_kzt, min_spend_kzt и step_size_kzt не могут быть отрицательными."

    order = {cid: i for i, cid in enumerate(d["channel_id"].drop_duplicates())}
    d["_ord"] = d["channel_id"].map(order)
    d = d.sort_values(["_ord", "tier"]).drop(columns="_ord").reset_index(drop=True)
    d["eff_slope"] = (1000.0 / d["unit_cost_kzt"]) * d["attention_factor"]
    d["eff_cpm_kzt"] = d["unit_cost_kzt"] / d["attention_factor"]

    channels = list(order.keys())
    ch_names, ch_rows = [], []
    min_spend, step, nonconcave = [], [], []
    for cid in channels:
        idx = np.flatnonzero((d["channel_id"] == cid).to_numpy())
        ch_rows.append(idx)
        ch_names.append(str(d.loc[idx[0], "channel"]))
        min_spend.append(float(d.loc[idx, "min_spend_kzt"].max()))
        step.append(float(d.loc[idx, "step_size_kzt"].max()))
        slopes = d.loc[idx, "eff_slope"].to_numpy()
        nonconcave.append(bool(np.any(slopes[1:] > slopes[:-1] * (1.0 + SLOPE_REL_EPS))) if len(idx) > 1 else False)

    prob = _Problem(
        df=d,
        seg_cols=seg_cols,
        n=len(d),
        slope=d["eff_slope"].to_numpy(dtype=float),
        cap=d["cap_kzt"].to_numpy(dtype=float),
        unit=d["unit_cost_kzt"].to_numpy(dtype=float),
        seg=d[seg_cols].to_numpy(dtype=float) if seg_cols else np.zeros((len(d), 0)),
        channels=channels,
        ch_names=ch_names,
        ch_rows=ch_rows,
        min_spend=np.array(min_spend, dtype=float),
        step=np.array(step, dtype=float),
        nonconcave=np.array(nonconcave, dtype=bool),
        warnings=warnings,
    )
    return prob, None


def _milp_requirements(p: _Problem) -> List[str]:
    reasons: List[str] = []
    names = [p.ch_names[c] for c in range(len(p.channels)) if p.min_spend[c] > 0]
    if names:
        reasons.append("Заданы минимальные бюджеты каналов (min_spend_kzt > 0): " + "; ".join(names)
                       + ". Канал либо выключен, либо получает не меньше минимума — бинарные переменные.")
    names = [p.ch_names[c] for c in range(len(p.channels)) if p.step[c] > 0]
    if names:
        reasons.append("Заданы шаги размещения (step_size_kzt > 0): " + "; ".join(names)
                       + ". Траты кратны пакету — целочисленные переменные.")
    names = [p.ch_names[c] for c in range(len(p.channels)) if p.nonconcave[c]]
    if names:
        reasons.append("Оптовая скидка (отдача растёт на старших ступенях): " + "; ".join(names)
                       + ". Ступень k+1 можно брать только после полного заполнения ступени k.")
    return reasons


# --------------------------------------------------------------------------------------
# Model building and solving
# --------------------------------------------------------------------------------------

def _build_model(p: _Problem, budget: Optional[float], seg_mins: Dict[str, float], kind: str, share: float,
                 use_milp: bool, objective: str) -> _Model:
    n = p.n
    n_ch = len(p.channels)
    col = n
    y_idx: Dict[int, int] = {}
    s_idx: Dict[int, int] = {}
    f_idx: Dict[Tuple[int, int], int] = {}
    if use_milp:
        for ch in range(n_ch):
            if p.min_spend[ch] > 0:
                y_idx[ch] = col
                col += 1
        for ch in range(n_ch):
            if p.step[ch] > 0:
                s_idx[ch] = col
                col += 1
        for ch in range(n_ch):
            if p.nonconcave[ch]:
                for k in range(len(p.ch_rows[ch]) - 1):
                    f_idx[(ch, k)] = col
                    col += 1
    b_idx: Optional[int] = None
    if objective == "min_budget":
        b_idx = col
        col += 1
    nvar = col

    lb = np.zeros(nvar)
    ub = np.full(nvar, np.inf)
    ub[:n] = p.cap
    integrality = np.zeros(nvar)
    capsum = [float(p.cap[p.ch_rows[ch]].sum()) for ch in range(n_ch)]
    for ch, j in y_idx.items():
        ub[j] = 1.0
        integrality[j] = 1
    for ch, j in s_idx.items():
        ub[j] = math.floor(capsum[ch] / p.step[ch] + 1e-9)
        integrality[j] = 1
    for key, j in f_idx.items():
        ub[j] = 1.0
        integrality[j] = 1

    c = np.zeros(nvar)
    if objective == "min_budget":
        c[b_idx] = 1.0
    else:
        c[:n] = -p.slope

    rows: List[_Row] = []

    def add(name: str, category: str, key: Any, entries: Dict[int, float], lo: float, hi: float) -> None:
        coef = np.zeros(nvar)
        for j, v in entries.items():
            coef[j] = v
        rows.append(_Row(name, category, key, coef, lo, hi))

    all_x = {j: 1.0 for j in range(n)}
    if objective == "min_budget":
        entries = dict(all_x)
        entries[b_idx] = -1.0
        add("Бюджет", "budget", None, entries, -np.inf, 0.0)
    else:
        add("Бюджет", "budget", None, all_x, -np.inf, float(budget))

    for name, m in seg_mins.items():
        j = p.seg_cols.index(name)
        if kind == "contacts":
            ent = {i: float(p.seg[i, j] * p.slope[i]) for i in range(n)}
            add(f"Сегмент «{name}»: эфф. контакты ≥ {_fmt(m)}", "segment", name, ent, float(m), np.inf)
        else:
            ent = {i: float((m - p.seg[i, j]) * p.slope[i]) for i in range(n)}
            add(f"Сегмент «{name}»: доля эфф. контактов ≥ {m:.0%}", "segment_share", name, ent, -np.inf, 0.0)

    if share < 1.0 - 1e-12:
        for ch in range(n_ch):
            ent = {int(i): 1.0 for i in p.ch_rows[ch]}
            if objective == "min_budget":
                ent[b_idx] = -share
                add(f"Доля канала «{p.ch_names[ch]}» ≤ {share:.0%} бюджета", "channel_share", ch, ent, -np.inf, 0.0)
            else:
                add(f"Доля канала «{p.ch_names[ch]}» ≤ {share:.0%} бюджета", "channel_share", ch, ent,
                    -np.inf, float(share * budget))

    if use_milp:
        for ch, j in y_idx.items():
            ent_lo = {int(i): 1.0 for i in p.ch_rows[ch]}
            ent_lo[j] = -float(p.min_spend[ch])
            add(f"MILP: минимум канала «{p.ch_names[ch]}»", "link_min", ch, ent_lo, 0.0, np.inf)
            ent_hi = {int(i): 1.0 for i in p.ch_rows[ch]}
            ent_hi[j] = -capsum[ch]
            add(f"MILP: включение канала «{p.ch_names[ch]}»", "link_on", ch, ent_hi, -np.inf, 0.0)
        for ch, j in s_idx.items():
            ent = {int(i): 1.0 for i in p.ch_rows[ch]}
            ent[j] = -float(p.step[ch])
            add(f"MILP: кратность пакету «{p.ch_names[ch]}»", "step", ch, ent, 0.0, 0.0)
        for (ch, k), j in f_idx.items():
            lo_row = int(p.ch_rows[ch][k])
            hi_row = int(p.ch_rows[ch][k + 1])
            add(f"MILP: ступень {k + 1} полна «{p.ch_names[ch]}»", "order_full", (ch, k),
                {lo_row: 1.0, j: -float(p.cap[lo_row])}, 0.0, np.inf)
            add(f"MILP: ступень {k + 2} после полной {k + 1} «{p.ch_names[ch]}»", "order_next", (ch, k),
                {hi_row: 1.0, j: -float(p.cap[hi_row])}, -np.inf, 0.0)

    return _Model(c=c, rows=rows, lb=lb, ub=ub, integrality=integrality, nvar=nvar, y_idx=y_idx, s_idx=s_idx,
                  f_idx=f_idx, b_idx=b_idx)


def _solve_lp(m: _Model, lb: Optional[np.ndarray] = None, ub: Optional[np.ndarray] = None) -> Dict[str, Any]:
    lbv = m.lb if lb is None else lb
    ubv = m.ub if ub is None else ub
    a_ub: List[np.ndarray] = []
    b_ub: List[float] = []
    ub_map: List[Tuple[int, float]] = []
    a_eq: List[np.ndarray] = []
    b_eq: List[float] = []
    for i, row in enumerate(m.rows):
        if np.isfinite(row.lb) and np.isfinite(row.ub) and row.ub == row.lb:
            a_eq.append(row.coef)
            b_eq.append(row.ub)
            continue
        if np.isfinite(row.ub):
            a_ub.append(row.coef)
            b_ub.append(row.ub)
            ub_map.append((i, 1.0))
        if np.isfinite(row.lb):
            a_ub.append(-row.coef)
            b_ub.append(-row.lb)
            ub_map.append((i, -1.0))
    bounds = [(float(lo), None if not np.isfinite(hi) else float(hi)) for lo, hi in zip(lbv, ubv)]
    res = linprog(
        m.c,
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(a_eq) if a_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=bounds,
        method="highs",
    )
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(int(res.status), "error")
    return {"status": status, "res": res, "ub_map": ub_map, "b_ub": np.array(b_ub), "x": res.x,
            "message": str(res.message)}


def _solve_milp(m: _Model) -> Dict[str, Any]:
    a = np.vstack([r.coef for r in m.rows])
    lo = np.array([r.lb for r in m.rows])
    hi = np.array([r.ub for r in m.rows])
    res = milp(
        c=m.c,
        constraints=LinearConstraint(a, lo, hi),
        integrality=m.integrality,
        bounds=Bounds(m.lb, m.ub),
        options={"mip_rel_gap": 1e-9, "time_limit": MILP_TIME_LIMIT_S, "disp": False},
    )
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(int(res.status), "error")
    if int(res.status) == 1 and res.x is not None:
        status = "limit"
    return {"status": status, "res": res, "x": res.x, "message": str(res.message)}


def _optimize(p: _Problem, budget: float, seg_mins: Dict[str, float], kind: str, share: float,
              use_milp: bool) -> Dict[str, Any]:
    model = _build_model(p, budget, seg_mins, kind, share, use_milp, "max_contacts")
    out: Dict[str, Any] = {"model": model, "use_milp": use_milp, "polished": False}
    if not use_milp:
        sol = _solve_lp(model)
        out.update(sol)
        return out
    sol = _solve_milp(model)
    out.update(sol)
    if sol["status"] in ("optimal", "limit") and sol["x"] is not None:
        # polish: fix the integer decisions and re-solve the continuous part for exactly feasible numbers
        xs = np.asarray(sol["x"], dtype=float)
        lbp = model.lb.copy()
        ubp = model.ub.copy()
        integer_cols = np.flatnonzero(model.integrality > 0)
        for j in integer_cols:
            v = float(np.round(xs[j]))
            lbp[j] = v
            ubp[j] = v
        pol = _solve_lp(model, lbp, ubp)
        if pol["status"] == "optimal" and pol["x"] is not None:
            raw_obj = float(np.dot(model.c, xs))
            pol_obj = float(np.dot(model.c, np.asarray(pol["x"], dtype=float)))
            if pol_obj <= raw_obj + 1e-7 * max(1.0, abs(raw_obj)):
                out["x"] = pol["x"]
                out["polished"] = True
    return out


def _min_budget(p: _Problem, seg_mins: Dict[str, float], kind: str, share: float,
                use_milp: bool) -> Optional[float]:
    """Smallest budget for which the given segment minimums can be met (None = unreachable at any budget)."""
    model = _build_model(p, None, seg_mins, kind, share, use_milp, "min_budget")
    sol = _solve_milp(model) if use_milp else _solve_lp(model)
    if sol["status"] not in ("optimal", "limit") or sol["x"] is None:
        return None
    return float(np.asarray(sol["x"], dtype=float)[model.b_idx])


# --------------------------------------------------------------------------------------
# Result assembly
# --------------------------------------------------------------------------------------

def _empty_result(params: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    return {
        "ok": False,
        "status": "error",
        "mode": None,
        "message": "",
        "warnings": list(warnings),
        "milp_reasons": [],
        "total_spend": 0.0,
        "total_eff_contacts": 0.0,
        "total_raw_contacts": 0.0,
        "allocation": pd.DataFrame(),
        "channel_summary": pd.DataFrame(),
        "constraints": pd.DataFrame(),
        "segment_contacts": {},
        "segment_shares": {},
        "primal_obj": None,
        "dual_obj": None,
        "primal_dual_gap": None,
        "max_constraint_violation": None,
        "mip_gap": None,
        "mip_best_bound": None,
        "shadow_price_budget": None,
        "marginal_eff_cpm": None,
        "threshold_eff_cpm": None,
        "dual_note": "",
        "min_feasible_budget": None,
        "infeasibility": [],
        "params": params,
    }


def _failure(message: str, params: Dict[str, Any], warnings: List[str], status: str = "error") -> Dict[str, Any]:
    out = _empty_result(params, warnings)
    out["status"] = status
    out["message"] = message
    return out


def _modeled_violation(p: _Problem, x: np.ndarray, budget: float, seg_mins: Dict[str, float], kind: str,
                       share: float) -> float:
    v = max(0.0, float(np.max(-x)), float(np.max(x - p.cap)), float(x.sum() - budget))
    total_eff = float(np.dot(p.slope, x))
    for name, m in seg_mins.items():
        j = p.seg_cols.index(name)
        got = float(np.dot(p.seg[:, j] * p.slope, x))
        if kind == "contacts":
            v = max(v, m - got)
        else:
            achieved = got / total_eff if total_eff > 0 else 0.0
            v = max(v, m - achieved) if total_eff > 0 else v
    if share < 1.0 - 1e-12:
        for ch in range(len(p.channels)):
            v = max(v, float(x[p.ch_rows[ch]].sum() - share * budget))
    return float(max(v, 0.0))


def _feature_violations(p: _Problem, x: np.ndarray) -> List[str]:
    """Violations of min_spend / step / tier-order rules (these are only modelled in MILP mode)."""
    out: List[str] = []
    for ch in range(len(p.channels)):
        rows = p.ch_rows[ch]
        spend = float(x[rows].sum())
        if p.min_spend[ch] > 0 and spend > _tol(spend) and spend < p.min_spend[ch] - _tol(p.min_spend[ch]):
            out.append(f"«{p.ch_names[ch]}»: {_fmt(spend)} ₸ меньше минимума {_fmt(p.min_spend[ch])} ₸")
        if p.step[ch] > 0 and spend > _tol(spend):
            r = spend / p.step[ch]
            if abs(r - round(r)) * p.step[ch] > _tol(spend):
                out.append(f"«{p.ch_names[ch]}»: {_fmt(spend)} ₸ не кратно пакету {_fmt(p.step[ch])} ₸")
        if p.nonconcave[ch]:
            for k in range(len(rows) - 1):
                lo, hi = rows[k], rows[k + 1]
                if x[hi] > _tol(x[hi]) and x[lo] < p.cap[lo] - _tol(p.cap[lo]):
                    out.append(f"«{p.ch_names[ch]}»: ступень {k + 2} занята при незаполненной ступени {k + 1}")
    return out


def _assemble(p: _Problem, sol: Dict[str, Any], budget: float, seg_mins: Dict[str, float], kind: str,
              share: float, use_milp: bool, params: Dict[str, Any], warnings: List[str],
              reasons: List[str]) -> Dict[str, Any]:
    res = sol["res"]
    x = np.asarray(sol["x"], dtype=float)[: p.n].copy()
    scale = max(1.0, float(np.max(p.cap)))
    x = np.where(np.abs(x) < 1e-9 * scale, 0.0, x)
    x = np.minimum(np.maximum(x, 0.0), p.cap)

    out = _empty_result(params, warnings)
    out["milp_reasons"] = list(reasons)
    out["ok"] = True
    out["status"] = "optimal" if sol["status"] == "optimal" else "feasible_time_limit"
    out["mode"] = "milp" if use_milp else "lp"

    total_spend = float(x.sum())
    eff = x * p.slope
    raw = x / p.unit * 1000.0
    total_eff = float(eff.sum())
    out["total_spend"] = total_spend
    out["total_eff_contacts"] = total_eff
    out["total_raw_contacts"] = float(raw.sum())

    # ---- duals (LP only) -------------------------------------------------------------
    marg_by_row: Dict[int, float] = {}
    cap_sp = np.full(p.n, np.nan)
    if not use_milp:
        marg = np.asarray(res.ineqlin.marginals, dtype=float)
        for (row_i, _sign), mg in zip(sol["ub_map"], marg):
            marg_by_row[row_i] = float(mg)
        upper = np.asarray(res.upper.marginals, dtype=float)[: p.n]
        cap_sp = -upper
        dual_min = float(np.dot(sol["b_ub"], marg) + np.dot(upper, p.cap))
        primal_obj = -float(res.fun)
        dual_obj = -dual_min
        out["primal_obj"] = primal_obj
        out["dual_obj"] = dual_obj
        out["primal_dual_gap"] = abs(primal_obj - dual_obj) / max(1.0, abs(primal_obj))
        out["dual_note"] = ("LP: теневые цены получены из двойственных переменных HiGHS "
                            "(ineqlin.marginals и upper.marginals).")
    else:
        out["primal_obj"] = total_eff
        out["dual_obj"] = None
        out["primal_dual_gap"] = None
        gap = getattr(res, "mip_gap", None)
        bound = getattr(res, "mip_dual_bound", None)
        out["mip_gap"] = None if gap is None or not np.isfinite(gap) else float(gap)
        out["mip_best_bound"] = None if bound is None or not np.isfinite(bound) else -float(bound)
        out["dual_note"] = ("MILP: в стандартном виде двойственные теневые цены не определены (задача невыпуклая "
                            "из-за бинарных и целочисленных переменных), поэтому shadow_price и marginal_eff_cpm "
                            "не вычисляются — это None. Для оценки предельной цены используйте кривую бюджета "
                            "(analytics.build_budget_curve, конечные разности).")
        if sol.get("polished"):
            out["dual_note"] += " Непрерывная часть решения уточнена повторным LP при фиксированных целых."

    out["max_constraint_violation"] = _modeled_violation(p, x, budget, seg_mins, kind, share)

    feature = _feature_violations(p, x)
    if feature and not use_milp:
        out["warnings"].append("LP-решение нарушает реальные ограничения, которые режим LP не моделирует: "
                               + "; ".join(feature) + ". Для допустимого плана используйте режим MILP.")

    # ---- allocation table -------------------------------------------------------------
    alloc = p.df[["channel_id", "channel", "tier"]].copy()
    alloc["spend_kzt"] = x
    alloc["cap_kzt"] = p.cap
    alloc["cap_used_pct"] = np.where(p.cap > 0, x / np.where(p.cap > 0, p.cap, 1.0) * 100.0, 0.0)
    alloc["unit_cost_kzt"] = p.unit
    alloc["attention_factor"] = p.df["attention_factor"].to_numpy(dtype=float)
    alloc["eff_slope"] = p.slope
    alloc["eff_cpm_kzt"] = p.df["eff_cpm_kzt"].to_numpy(dtype=float)
    alloc["raw_contacts"] = raw
    alloc["eff_contacts"] = eff
    alloc["cap_shadow_price"] = cap_sp
    for extra in ("channel_group", "cost_type", "data_status", "source"):
        if extra in p.df.columns:
            alloc[extra] = p.df[extra].to_numpy()
    out["allocation"] = alloc

    # ---- channel summary --------------------------------------------------------------
    srows = []
    for ch in range(len(p.channels)):
        idx = p.ch_rows[ch]
        sp = float(x[idx].sum())
        ec = float(eff[idx].sum())
        srows.append({
            "channel_id": p.channels[ch],
            "channel": p.ch_names[ch],
            "in_plan": sp > _tol(sp) and sp > 1e-9,
            "spend_kzt": sp,
            "share_of_budget_pct": sp / budget * 100.0,
            "raw_contacts": float(raw[idx].sum()),
            "eff_contacts": ec,
            "avg_eff_cpm_kzt": sp / ec * 1000.0 if ec > 0 else np.nan,
            "min_spend_kzt": float(p.min_spend[ch]),
            "step_size_kzt": float(p.step[ch]),
        })
    out["channel_summary"] = pd.DataFrame(srows)

    # ---- segments ---------------------------------------------------------------------
    seg_contacts: Dict[str, float] = {}
    seg_shares: Dict[str, float] = {}
    for j, name in enumerate(p.seg_cols):
        got = float(np.dot(p.seg[:, j] * p.slope, x))
        seg_contacts[name] = got
        seg_shares[name] = got / total_eff if total_eff > 0 else 0.0
    out["segment_contacts"] = seg_contacts
    out["segment_shares"] = seg_shares

    # ---- constraints table --------------------------------------------------------------
    model: _Model = sol["model"]
    shadow: Dict[Tuple[str, Any], float] = {}
    if not use_milp:
        for row_i, row in enumerate(model.rows):
            if row_i not in marg_by_row:
                continue
            mg = marg_by_row[row_i]
            if row.category == "budget":
                shadow[("budget", None)] = -mg
            elif row.category == "segment":
                shadow[("segment", row.key)] = mg
            elif row.category == "segment_share":
                shadow[("segment_share", row.key)] = mg * total_eff
            elif row.category == "channel_share":
                shadow[("channel_share", row.key)] = -mg
    crow: List[Dict[str, Any]] = []

    def add_row(name: str, lhs: float, rhs: float, slack: float, sp: Optional[float], unit: str) -> None:
        crow.append({"name": name, "lhs": lhs, "rhs": rhs, "slack": slack,
                     "binding": bool(abs(slack) <= BIND_REL_TOL * max(1.0, abs(rhs))),
                     "shadow_price": sp, "unit": unit})

    add_row("Бюджет (сумма расходов ≤ бюджет)", total_spend, budget, budget - total_spend,
            shadow.get(("budget", None)), "эфф. контактов на +1 ₸ бюджета")
    for name, m in seg_mins.items():
        if kind == "contacts":
            got = seg_contacts[name]
            add_row(f"Сегмент «{name}»: эфф. контакты ≥ {_fmt(m)}", got, m, got - m,
                    shadow.get(("segment", name)), "эфф. контактов на +1 эфф. контакт минимума")
        else:
            got = seg_shares[name]
            add_row(f"Сегмент «{name}»: доля эфф. контактов ≥ {m:.0%}", got, m, got - m,
                    shadow.get(("segment_share", name)), "эфф. контактов на +100 п.п. минимальной доли")
    if share < 1.0 - 1e-12:
        for ch in range(len(p.channels)):
            sp = float(x[p.ch_rows[ch]].sum())
            add_row(f"Доля канала «{p.ch_names[ch]}» ≤ {share:.0%} бюджета", sp, share * budget,
                    share * budget - sp, shadow.get(("channel_share", ch)), "эфф. контактов на +1 ₸ лимита канала")
    if use_milp:
        for ch in range(len(p.channels)):
            if p.min_spend[ch] > 0:
                sp = float(x[p.ch_rows[ch]].sum())
                on = sp > _tol(sp) and sp > 1e-9
                crow.append({"name": f"Минимум канала «{p.ch_names[ch]}»: 0 или ≥ {_fmt(p.min_spend[ch])} ₸",
                             "lhs": sp, "rhs": float(p.min_spend[ch]),
                             "slack": (sp - p.min_spend[ch]) if on else np.nan,
                             "binding": bool(on and abs(sp - p.min_spend[ch]) <= _tol(p.min_spend[ch])),
                             "shadow_price": None, "unit": "бинарное решение (канал выключен или ≥ минимума)"})
    out["constraints"] = pd.DataFrame(crow)

    # ---- marginal price ---------------------------------------------------------------
    used = p.df["eff_cpm_kzt"].to_numpy(dtype=float)[x > 1e-9]
    out["threshold_eff_cpm"] = float(used.max()) if len(used) else None
    if not use_milp:
        lam = shadow.get(("budget", None))
        out["shadow_price_budget"] = lam
        if lam is not None and lam > 1e-12:
            out["marginal_eff_cpm"] = 1000.0 / lam
            out["threshold_eff_cpm"] = out["marginal_eff_cpm"]
        else:
            out["marginal_eff_cpm"] = None
            out["dual_note"] += (" Бюджет не ограничивает решение (теневая цена 0): все доступные ступени заполнены "
                                 "или ограничены другими условиями, предельной цены нет.")

    if sol["status"] == "limit":
        out["warnings"].append("MILP остановлен по лимиту времени: решение допустимо, но оптимальность не доказана "
                               f"(mip_gap = {out['mip_gap']}).")
    out["message"] = (f"Режим {out['mode'].upper()}: {_fmt(total_eff)} эффективных контактов "
                      f"при расходе {_fmt(total_spend)} ₸ из {_fmt(budget)} ₸.")
    return out


# --------------------------------------------------------------------------------------
# Infeasibility diagnostics
# --------------------------------------------------------------------------------------

def _share_structural_message(p: _Problem, seg_mins: Dict[str, float]) -> Optional[str]:
    lines: List[str] = []
    for name, m in seg_mins.items():
        j = p.seg_cols.index(name)
        best = float(p.seg[:, j].max())
        if m > best + 1e-9:
            row = int(np.argmax(p.seg[:, j]))
            lines.append(f"Минимальная доля сегмента «{name}» = {m:.0%} недостижима: максимальная доля этого сегмента "
                         f"в любой ступени — {best:.0%} («{p.df.loc[row, 'channel']}»), усреднением выше не получить.")
    if not lines and sum(seg_mins.values()) > 1.0 + 1e-9:
        lines.append(f"Сумма минимальных долей сегментов {sum(seg_mins.values()):.0%} превышает 100%.")
    if not lines:
        return None
    return "\n".join(lines) + "\nУвеличение бюджета здесь не поможет: ограничения по долям не зависят от масштаба."


def _infeasible_result(message: str, details: List[Dict[str, Any]], min_budget: Optional[float],
                       params: Dict[str, Any], warnings: List[str], reasons: List[str],
                       mode: str) -> Dict[str, Any]:
    out = _failure(message, params, warnings, status="infeasible")
    out["mode"] = mode
    out["milp_reasons"] = list(reasons)
    out["infeasibility"] = details
    out["min_feasible_budget"] = min_budget
    return out


def _diagnose_infeasible(p: _Problem, budget: float, seg_mins: Dict[str, float], kind: str, share: float,
                         use_milp: bool, params: Dict[str, Any], warnings: List[str],
                         reasons: List[str]) -> Dict[str, Any]:
    mode = "milp" if use_milp else "lp"
    if kind != "contacts" or not seg_mins:
        msg = ("Задача не имеет допустимого решения при заданных ограничениях. "
               "Ослабьте минимумы по сегментам или лимит доли канала.")
        return _infeasible_result(msg, [], None, params, warnings, reasons, mode)

    total_need = _min_budget(p, seg_mins, kind, share, use_milp)
    details: List[Dict[str, Any]] = []
    lines: List[str] = []
    for name, m in seg_mins.items():
        need = _min_budget(p, {name: m}, kind, share, use_milp)
        details.append({"segment": name, "min_contacts": m, "required_budget": need})
        if need is None:
            lines.append(f"Сегмент «{name}»: минимум {_fmt(m)} эфф. контактов недостижим при любом бюджете — "
                         "ёмкости ступеней (cap_kzt) и лимит доли канала не позволяют набрать столько.")
        elif need > budget + 1e-6:
            lines.append(f"Сегмент «{name}»: для минимума {_fmt(m)} эфф. контактов нужно не менее {_fmt(need)} ₸, "
                         f"доступно {_fmt(budget)} ₸ (не хватает {_fmt(need - budget)} ₸).")
    if total_need is None:
        lines.append("Минимумы по сегментам несовместны даже при неограниченном бюджете.")
    else:
        if not lines:
            lines.append("Каждый минимум по отдельности достижим, но вместе они требуют больше бюджета, чем доступно.")
        lines.append(f"Нужно минимум {_fmt(total_need)} ₸ медиабюджета (min_feasible_budget), доступно {_fmt(budget)} ₸.")
    return _infeasible_result("\n".join(lines), details, total_need, params, warnings, reasons, mode)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------

def solve_budget(df_clean: pd.DataFrame,
                 segment_cols: Optional[List[str]],
                 net_media_budget: float,
                 seg_mins: Optional[Dict[str, float]] = None,
                 max_channel_share: float = 1.0,
                 force_mode: str = "auto",
                 seg_mins_kind: str = "share") -> Dict[str, Any]:
    """Optimal allocation of the net media budget over channel tiers.

    force_mode: "auto" (MILP only when needed), "lp" (ignore min_spend / step / tier order, with a warning)
                or "milp" (always use the mixed-integer model).
    seg_mins_kind: "share" (minimum share of effective contacts, 0..1, as in core.validator) or
                   "contacts" (minimum absolute number of effective contacts in the segment).

    Returns a dict with ok, status, mode, message, warnings, milp_reasons, totals, allocation,
    channel_summary, constraints (name, lhs, rhs, slack, binding, shadow_price, unit), primal_obj, dual_obj,
    primal_dual_gap, max_constraint_violation, marginal_eff_cpm, min_feasible_budget and the call params.
    """
    warnings: List[str] = []
    params: Dict[str, Any] = {
        "segment_cols": list(segment_cols or []),
        "net_media_budget": net_media_budget,
        "seg_mins": dict(seg_mins or {}),
        "max_channel_share": max_channel_share,
        "force_mode": force_mode,
        "seg_mins_kind": seg_mins_kind,
    }

    mode_req = str(force_mode).strip().lower()
    if mode_req not in ("auto", "lp", "milp"):
        return _failure("force_mode должен быть 'auto', 'lp' или 'milp'.", params, warnings)
    kind = str(seg_mins_kind).strip().lower()
    if kind not in ("share", "contacts"):
        return _failure("seg_mins_kind должен быть 'share' или 'contacts'.", params, warnings)
    try:
        budget = float(net_media_budget)
    except (TypeError, ValueError):
        budget = float("nan")
    if not math.isfinite(budget) or budget <= 0:
        return _failure("Медиабюджет должен быть положительным числом.", params, warnings)
    try:
        share = float(max_channel_share)
    except (TypeError, ValueError):
        share = float("nan")
    if not math.isfinite(share) or not (0.0 < share <= 1.0):
        return _failure("max_channel_share должен лежать в диапазоне (0; 1].", params, warnings)

    clean_mins: Dict[str, float] = {}
    for key, raw_val in (seg_mins or {}).items():
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return _failure(f"seg_mins[{key}] должен быть числом.", params, warnings)
        if not math.isfinite(val) or val < 0:
            return _failure(f"seg_mins[{key}] должен быть неотрицательным числом.", params, warnings)
        if kind == "share" and val > 1.0:
            return _failure(f"seg_mins[{key}] = {val:g}: для seg_mins_kind='share' доля должна быть от 0 до 1 "
                            "(для абсолютных контактов укажите seg_mins_kind='contacts').", params, warnings)
        if val > 0:
            clean_mins[str(key)] = val

    prob, err = _prepare(df_clean, segment_cols)
    if err is not None or prob is None:
        return _failure(err or "Не удалось подготовить задачу.", params, warnings)
    warnings.extend(prob.warnings)
    unknown = [k for k in clean_mins if k not in prob.seg_cols]
    if unknown:
        return _failure("seg_mins: нет сегментов " + ", ".join(unknown) + " среди segment_cols.", params, warnings)

    reasons = _milp_requirements(prob)
    if mode_req == "milp":
        use_milp = True
    elif mode_req == "lp":
        use_milp = False
        if reasons:
            warnings.append("Принудительный режим LP: не учитываются условия, требующие MILP — "
                            + " | ".join(reasons))
    else:
        use_milp = bool(reasons)

    if clean_mins and kind == "share":
        structural = _share_structural_message(prob, clean_mins)
        if structural:
            return _infeasible_result(structural, [], None, params, warnings, reasons, "milp" if use_milp else "lp")

    sol = _optimize(prob, budget, clean_mins, kind, share, use_milp)
    if sol["status"] == "infeasible":
        return _diagnose_infeasible(prob, budget, clean_mins, kind, share, use_milp, params, warnings, reasons)
    if sol["status"] not in ("optimal", "limit") or sol.get("x") is None:
        return _failure("Солвер не нашёл решения: " + str(sol.get("message", "")), params, warnings)

    result = _assemble(prob, sol, budget, clean_mins, kind, share, use_milp, params, warnings, reasons)
    if clean_mins and kind == "share" and result["total_spend"] <= 1e-9:
        msg = ("Минимальные доли сегментов несовместны с ёмкостью каналов: допустимо только нулевое размещение. "
               "Ослабьте seg_mins или добавьте каналы с нужной аудиторией.")
        return _infeasible_result(msg, [], None, params, warnings, reasons, "milp" if use_milp else "lp")
    if result["total_spend"] <= 1e-9:
        result["warnings"].append("Бюджет меньше минимального бюджета любого доступного канала: план пустой.")
    return result
