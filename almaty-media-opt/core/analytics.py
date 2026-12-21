"""core/analytics.py - analysis on top of core.solver results.

Everything here re-uses solve_budget (LP / MILP), so it is Operations Research tooling, not ML.
All explanations are in Russian and state clearly which numbers are confirmed rates and which are
editable assumptions (the flags live in the data_status column of the dataset).
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .solver import solve_budget

SUMMARY_COLUMNS = ["scenario", "total_spend_kzt", "eff_contacts", "avg_eff_cpm_kzt", "opt_gain_vs_scenario_pct",
                   "budget_to_match_kzt", "budget_saved_kzt", "budget_saved_pct"]


def _fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def _resolve(df_clean: pd.DataFrame, params: Dict[str, Any], budget: Optional[float] = None) -> Dict[str, Any]:
    return solve_budget(
        df_clean,
        params.get("segment_cols"),
        params["net_media_budget"] if budget is None else budget,
        seg_mins=params.get("seg_mins"),
        max_channel_share=params.get("max_channel_share", 1.0),
        force_mode=params.get("force_mode", "auto"),
        seg_mins_kind=params.get("seg_mins_kind", "share"),
    )


# --------------------------------------------------------------------------------------
# 1. Comparison with baselines
# --------------------------------------------------------------------------------------

def _current_vector(df_clean: pd.DataFrame, alloc: pd.DataFrame) -> np.ndarray:
    if "current_spend_kzt" not in df_clean.columns:
        return np.zeros(len(alloc))
    cur = pd.to_numeric(df_clean["current_spend_kzt"], errors="coerce").fillna(0.0)
    lookup = cur.groupby([df_clean["channel_id"], pd.to_numeric(df_clean["tier"])]).sum()
    return np.array([float(lookup.get((c, t), 0.0)) for c, t in zip(alloc["channel_id"], alloc["tier"])])


def _equal_split(alloc: pd.DataFrame, budget: float) -> np.ndarray:
    """Equal division of the budget over channels (water-filling when a channel hits its capacity)."""
    ch_ids = list(dict.fromkeys(alloc["channel_id"]))
    caps = {cid: float(alloc.loc[alloc["channel_id"] == cid, "cap_kzt"].sum()) for cid in ch_ids}
    give = {cid: 0.0 for cid in ch_ids}
    remaining = float(budget)
    active = [cid for cid in ch_ids if caps[cid] > 1e-9]
    for _ in range(len(ch_ids) + 1):
        if remaining <= 1e-9 or not active:
            break
        per = remaining / len(active)
        spent = 0.0
        nxt = []
        for cid in active:
            room = caps[cid] - give[cid]
            add = min(per, room)
            give[cid] += add
            spent += add
            if room - add > 1e-9:
                nxt.append(cid)
        remaining -= spent
        active = nxt
    x = np.zeros(len(alloc))
    for cid in ch_ids:
        left = give[cid]
        for i in np.flatnonzero((alloc["channel_id"] == cid).to_numpy()):
            take = min(float(alloc["cap_kzt"].iloc[i]), left)
            x[i] = take
            left -= take
    return x


def _budget_to_match(df_clean: pd.DataFrame, params: Dict[str, Any], target: float, upper: float) -> Optional[float]:
    """Smallest budget at which the optimal plan reaches `target` effective contacts (bisection)."""
    if target <= 0:
        return 0.0

    def reach(b: float) -> bool:
        if b <= 0:
            return False
        r = _resolve(df_clean, params, b)
        return bool(r["ok"]) and r["total_eff_contacts"] >= target * (1.0 - 1e-9) - 1e-9

    hi = float(upper)
    if not reach(hi):
        return None
    lo = 0.0
    for _ in range(60):
        if hi - lo <= max(1.0, 1e-7 * hi):
            break
        mid = 0.5 * (lo + hi)
        if reach(mid):
            hi = mid
        else:
            lo = mid
    return hi


def compare_with_baseline(df_clean: pd.DataFrame, opt_result: Dict[str, Any], net_media_budget: float) -> Dict[str, Any]:
    """Compare the optimum with the user's current spend and with an equal split over channels.

    Returns {"summary": DataFrame, "by_channel": DataFrame, "notes": [...], uplift / savings scalars}.
    Savings are found by bisection: the smallest budget at which the optimal plan (same constraints)
    delivers as many effective contacts as the baseline scenario.
    """
    notes: List[str] = []
    result: Dict[str, Any] = {"summary": pd.DataFrame(columns=SUMMARY_COLUMNS), "by_channel": pd.DataFrame(),
                              "notes": notes, "uplift_vs_current_pct": None, "uplift_vs_equal_pct": None,
                              "saved_vs_current_kzt": None, "saved_vs_equal_kzt": None}
    if not opt_result or not opt_result.get("ok"):
        notes.append("Сравнение невозможно: оптимальный план не построен ("
                     + str((opt_result or {}).get("message", "нет результата")) + ").")
        return result

    budget = float(net_media_budget)
    params = dict(opt_result["params"])
    params["net_media_budget"] = budget
    alloc = opt_result["allocation"]
    slope = alloc["eff_slope"].to_numpy(dtype=float)
    cap = alloc["cap_kzt"].to_numpy(dtype=float)
    opt_x = alloc["spend_kzt"].to_numpy(dtype=float)
    opt_contacts = float(opt_result["total_eff_contacts"])
    opt_spend = float(opt_x.sum())

    cur_x = _current_vector(df_clean, alloc)
    eq_x = _equal_split(alloc, budget)

    if np.any(cur_x > cap + 1e-6):
        notes.append("Текущие траты на некоторых ступенях превышают cap_kzt: отдача посчитана как заданно в таблице.")

    scenarios: List[Tuple[str, np.ndarray]] = [("Оптимум (" + str(opt_result["mode"]).upper() + ")", opt_x)]
    if cur_x.sum() > 0:
        scenarios.append(("Текущие траты (current_spend_kzt)", cur_x))
    else:
        notes.append("current_spend_kzt = 0 по всем каналам: сравнение с текущими тратами пропущено.")
    scenarios.append(("Равное деление между каналами", eq_x))

    # equal split is a naive reference: report if it breaks real channel rules
    ch_ids = list(dict.fromkeys(alloc["channel_id"]))
    df_ch = df_clean.drop_duplicates("channel_id").set_index("channel_id")
    broken: List[str] = []
    for cid in ch_ids:
        sp = float(eq_x[(alloc["channel_id"] == cid).to_numpy()].sum())
        if cid in df_ch.index and sp > 1e-9:
            mn = float(df_ch.loc[cid, "min_spend_kzt"]) if "min_spend_kzt" in df_ch.columns else 0.0
            if mn > 0 and sp < mn - 1e-6:
                broken.append(str(df_ch.loc[cid, "channel"]))
    if broken:
        notes.append("Равное деление — наивный ориентир: оно нарушает минимальные бюджеты каналов ("
                     + "; ".join(broken) + "), поэтому как реальный план неосуществимо.")

    rows: List[Dict[str, Any]] = []
    for name, x in scenarios:
        spend = float(x.sum())
        contacts = float(np.dot(slope, x))
        is_opt = name.startswith("Оптимум")
        gain = None if is_opt or contacts <= 0 else (opt_contacts / contacts - 1.0) * 100.0
        need = None
        saved = None
        saved_pct = None
        if not is_opt and contacts > 0:
            need = _budget_to_match(df_clean, params, contacts, max(budget, spend))
            if need is not None:
                saved = spend - need
                saved_pct = saved / spend * 100.0 if spend > 0 else None
        rows.append({
            "scenario": name,
            "total_spend_kzt": spend,
            "eff_contacts": contacts,
            "avg_eff_cpm_kzt": spend / contacts * 1000.0 if contacts > 0 else np.nan,
            "opt_gain_vs_scenario_pct": gain if gain is not None else np.nan,
            "budget_to_match_kzt": need if need is not None else np.nan,
            "budget_saved_kzt": saved if saved is not None else np.nan,
            "budget_saved_pct": saved_pct if saved_pct is not None else np.nan,
        })
    result["summary"] = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)

    by = pd.DataFrame({"channel_id": alloc["channel_id"], "channel": alloc["channel"],
                       "optimal_kzt": opt_x, "current_kzt": cur_x, "equal_split_kzt": eq_x})
    by = by.groupby(["channel_id", "channel"], sort=False, as_index=False).sum()
    by["optimal_minus_current_kzt"] = by["optimal_kzt"] - by["current_kzt"]
    result["by_channel"] = by

    for row in rows:
        if row["scenario"].startswith("Текущие"):
            result["uplift_vs_current_pct"] = row["opt_gain_vs_scenario_pct"]
            result["saved_vs_current_kzt"] = row["budget_saved_kzt"]
        if row["scenario"].startswith("Равное"):
            result["uplift_vs_equal_pct"] = row["opt_gain_vs_scenario_pct"]
            result["saved_vs_equal_kzt"] = row["budget_saved_kzt"]
    if abs(opt_spend - budget) > 0.01 * budget:
        notes.append(f"Оптимальный план тратит {_fmt(opt_spend)} ₸ из {_fmt(budget)} ₸: остаток не даёт прироста "
                     "контактов при заданных ёмкостях и ограничениях.")
    return result


# --------------------------------------------------------------------------------------
# 2. Budget curve
# --------------------------------------------------------------------------------------

def build_budget_curve(df_clean: pd.DataFrame,
                       segment_cols: Optional[List[str]],
                       b_min: float,
                       b_max: float,
                       n_points: int = 25,
                       seg_mins: Optional[Dict[str, float]] = None,
                       max_channel_share: float = 1.0,
                       force_mode: str = "auto",
                       seg_mins_kind: str = "share") -> pd.DataFrame:
    """Budget -> effective contacts and marginal effective CPM (diminishing returns curve).

    marginal_eff_cpm comes from LP duals when available; in MILP mode (no duals) it is estimated by finite
    differences between neighbouring budgets, which the column marginal_source states explicitly.
    """
    if not (b_min > 0 and b_max > b_min):
        raise ValueError("Нужно 0 < b_min < b_max.")
    if n_points < 2:
        raise ValueError("n_points должен быть не меньше 2.")
    rows: List[Dict[str, Any]] = []
    for b in np.linspace(float(b_min), float(b_max), int(n_points)):
        r = solve_budget(df_clean, segment_cols, float(b), seg_mins=seg_mins, max_channel_share=max_channel_share,
                         force_mode=force_mode, seg_mins_kind=seg_mins_kind)
        ok = bool(r["ok"])
        used = int(r["channel_summary"]["in_plan"].sum()) if ok else 0
        mc = r.get("marginal_eff_cpm")
        rows.append({
            "budget_kzt": float(b),
            "ok": ok,
            "mode": r.get("mode"),
            "total_spend_kzt": r["total_spend"] if ok else np.nan,
            "total_eff_contacts": r["total_eff_contacts"] if ok else np.nan,
            "avg_eff_cpm_kzt": (r["total_spend"] / r["total_eff_contacts"] * 1000.0)
            if ok and r["total_eff_contacts"] > 0 else np.nan,
            "marginal_eff_cpm": mc if mc is not None else np.nan,
            "marginal_source": "dual" if mc is not None else "",
            "n_channels": used,
        })
    curve = pd.DataFrame(rows)
    spend = curve["total_spend_kzt"].to_numpy(dtype=float)
    contacts = curve["total_eff_contacts"].to_numpy(dtype=float)
    last = len(curve) - 1
    for i in range(len(curve)):
        if not curve.loc[i, "ok"] or curve.loc[i, "marginal_source"] == "dual":
            continue
        j = i + 1 if i < last else i - 1
        if not curve.loc[j, "ok"] or abs(spend[j] - spend[i]) < 1e-9:
            continue
        slope_fd = (contacts[j] - contacts[i]) / (spend[j] - spend[i])
        if slope_fd > 1e-12:
            curve.loc[i, "marginal_eff_cpm"] = 1000.0 / slope_fd
            curve.loc[i, "marginal_source"] = "finite_difference"
    return curve


# --------------------------------------------------------------------------------------
# 3. Explanations for channels with zero allocation
# --------------------------------------------------------------------------------------

def _entry_multiplier(df_clean: pd.DataFrame, params: Dict[str, Any], channel_id: str,
                      guess: float) -> Optional[float]:
    """Smallest factor m (on effective contacts per tenge) at which the channel enters the plan, by re-solving."""

    def enters(m: float) -> bool:
        d = df_clean.copy()
        mask = d["channel_id"] == channel_id
        d.loc[mask, "attention_factor"] = pd.to_numeric(d.loc[mask, "attention_factor"]).astype(float) * m
        r = _resolve(d, params)
        if not r["ok"]:
            return False
        s = r["channel_summary"]
        return float(s.loc[s["channel_id"] == channel_id, "spend_kzt"].iloc[0]) > 1e-6

    hi = max(guess * 1.02, 1.05)
    tries = 0
    while not enters(hi):
        hi *= 1.6
        tries += 1
        if hi > 25.0 or tries > 8:
            return None
    lo = 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if enters(mid):
            hi = mid
        else:
            lo = mid
    return hi


def explain_decisions(df_clean: pd.DataFrame, opt_result: Dict[str, Any], verify: bool = True) -> List[str]:
    """Russian explanations for every channel that received 0 tenge.

    Compares the channel's raw CPM and effective CPM (raw / attention_factor) with the plan's entry threshold
    (marginal effective CPM from the LP duals, or the worst used tier in MILP mode) and states the
    attention_factor or discount at which the channel would enter. With verify=True the entry point is
    confirmed by re-solving the model, so it accounts for every active constraint.
    """
    if not opt_result or not opt_result.get("ok"):
        return ["План не построен: " + str((opt_result or {}).get("message", "нет результата")) + "."]
    params = dict(opt_result["params"])
    summary = opt_result["channel_summary"]
    alloc = opt_result["allocation"]
    out: List[str] = []

    thr = opt_result.get("marginal_eff_cpm")
    if thr is None:
        thr = opt_result.get("threshold_eff_cpm")
    cons = opt_result["constraints"]
    active_other: List[str] = []
    if len(cons):
        for _, c in cons.iterrows():
            if bool(c["binding"]) and str(c["name"]).startswith(("Сегмент", "Доля канала")):
                active_other.append(str(c["name"]))

    in_alloc = set(alloc["channel_id"])
    if "channel_id" in df_clean.columns and "channel" in df_clean.columns:
        for _, r in df_clean.drop_duplicates("channel_id").iterrows():
            if r["channel_id"] not in in_alloc:
                ctype = str(r["cost_type"]) if "cost_type" in df_clean.columns else "?"
                out.append(f"«{r['channel']}»: исключён из оптимизации — цена в {ctype} не переводится в эффективные "
                           "контакты без CTR/конверсии, смешивать единицы нельзя.")

    zero = summary.loc[summary["spend_kzt"] <= 1e-9]
    for _, ch in zero.iterrows():
        cid = ch["channel_id"]
        t1 = alloc.loc[alloc["channel_id"] == cid].sort_values("tier").iloc[0]
        raw = float(t1["unit_cost_kzt"])
        att = float(t1["attention_factor"])
        eff = float(t1["eff_cpm_kzt"])
        status = str(t1["data_status"]) if "data_status" in alloc.columns else ""
        status_note = ""
        if status == "user_input":
            status_note = " Ставка канала — плейсхолдер user_input: сначала замените её на цифру из КП оператора."
        head = (f"«{ch['channel']}»: 0 ₸. Сырой CPM {raw:,.0f} ₸ → эффективный {eff:,.0f} ₸ "
                f"(attention_factor {att:g}).").replace(",", " ")
        if thr is None:
            out.append(head + " Порог входа не определён: бюджет не ограничивает план, канал не вошёл из-за "
                       "других условий (лимиты долей, сегменты)." + status_note)
            continue
        if eff > thr * (1.0 + 1e-9):
            gap_pct = (eff / thr - 1.0) * 100.0
            text = (f"{head} Порог входа плана ≈ {thr:,.0f} ₸ за 1000 эффективных контактов — канал дороже "
                    f"на {gap_pct:.0f}%.").replace(",", " ")
            m = _entry_multiplier(df_clean, params, str(cid), eff / thr) if verify else eff / thr
            if m is None:
                text += " Даже при росте отдачи в 25 раз канал не входит в план из-за других ограничений."
            else:
                text += (f" Войдёт в план при attention_factor ≈ {att * m:.2f} (×{m:.2f}) либо при скидке на ставку "
                         f"≈ {(1.0 - 1.0 / m) * 100.0:.0f}% (CPM ≈ {raw / m:,.0f} ₸)").replace(",", " ")
                text += ", проверено повторным решением." if verify else " (оценка по порогу без перерасчёта)."
            if active_other:
                text += " Активные ограничения сдвигают порог: " + "; ".join(active_other) + "."
            out.append(text + status_note)
        else:
            reasons: List[str] = []
            if float(ch["min_spend_kzt"]) > 0:
                reasons.append(f"канал требует минимум {_fmt(float(ch['min_spend_kzt']))} ₸ или ничего, и такой "
                               "минимум оказался выгоднее потратить в других каналах")
            if float(ch["step_size_kzt"]) > 0:
                reasons.append(f"траты должны быть кратны пакету {_fmt(float(ch['step_size_kzt']))} ₸")
            if active_other:
                reasons.append("действуют ограничения: " + "; ".join(active_other))
            if not reasons:
                reasons.append("бюджет уже распределён по каналам с не худшей эффективной ценой")
            out.append(head + f" Цена не выше порога входа ≈ {thr:,.0f} ₸, но канал не вошёл: ".replace(",", " ")
                       + "; ".join(reasons) + "." + status_note)

    if not out:
        out.append("Все каналы получили ненулевую аллокацию — объяснять нечего.")
    return out


# --------------------------------------------------------------------------------------
# 4. Price stress test
# --------------------------------------------------------------------------------------

def stress_test_prices(df_clean: pd.DataFrame,
                       segment_cols: Optional[List[str]],
                       net_media_budget: float,
                       shocks: Sequence[float] = (-0.20, -0.10, 0.0, 0.10, 0.20),
                       seg_mins: Optional[Dict[str, float]] = None,
                       max_channel_share: float = 1.0,
                       force_mode: str = "auto",
                       seg_mins_kind: str = "share") -> Dict[str, Any]:
    """Stability of the plan when CPM rates move.

    Two views: "uniform" (all rates shift together) and "by_channel" (one channel's rate shifts, others stay).
    For each scenario we report effective contacts after re-optimisation, contacts if the base plan were kept
    unchanged ("fixed plan"), the regret between them and which channels stay in the plan.
    core_channels are in the plan in every scenario; fragile_channels drop out in at least one.
    """
    params = {"segment_cols": list(segment_cols or []), "net_media_budget": float(net_media_budget),
              "seg_mins": dict(seg_mins or {}), "max_channel_share": max_channel_share,
              "force_mode": force_mode, "seg_mins_kind": seg_mins_kind}
    base = _resolve(df_clean, params)
    out: Dict[str, Any] = {"uniform": pd.DataFrame(), "by_channel": pd.DataFrame(), "core_channels": [],
                           "fragile_channels": [], "entering_channels": [], "notes": []}
    if not base["ok"]:
        out["notes"].append("Стресс-тест невозможен: базовый план не построен (" + str(base["message"]) + ").")
        return out

    alloc = base["allocation"]
    x_base = alloc["spend_kzt"].to_numpy(dtype=float)
    slope_base = alloc["eff_slope"].to_numpy(dtype=float)
    base_contacts = float(base["total_eff_contacts"])
    names = dict(zip(base["channel_summary"]["channel_id"], base["channel_summary"]["channel"]))
    base_set = set(base["channel_summary"].loc[base["channel_summary"]["in_plan"], "channel_id"])

    def scale(d: pd.DataFrame, factor: float, channel_id: Optional[str]) -> pd.DataFrame:
        e = d.copy()
        mask = np.ones(len(e), dtype=bool) if channel_id is None else (e["channel_id"] == channel_id).to_numpy()
        e.loc[mask, "unit_cost_kzt"] = pd.to_numeric(e.loc[mask, "unit_cost_kzt"]).astype(float) * factor
        return e

    def fixed_contacts(factor: float, channel_id: Optional[str]) -> float:
        f = np.ones(len(alloc))
        if channel_id is None:
            f[:] = factor
        else:
            f[(alloc["channel_id"] == channel_id).to_numpy()] = factor
        return float(np.dot(slope_base / f, x_base))

    def plan_set(r: Dict[str, Any]) -> set:
        s = r["channel_summary"]
        return set(s.loc[s["in_plan"], "channel_id"])

    scenario_sets: List[set] = [base_set]
    uni_rows: List[Dict[str, Any]] = []
    for s in shocks:
        d = scale(df_clean, 1.0 + float(s), None)
        r = _resolve(d, params)
        fixed = fixed_contacts(1.0 + float(s), None)
        if r["ok"]:
            scenario_sets.append(plan_set(r))
            reopt = float(r["total_eff_contacts"])
            members = "; ".join(names[c] for c in names if c in plan_set(r))
        else:
            reopt, members = np.nan, "нет допустимого плана"
        uni_rows.append({"shock_pct": float(s) * 100.0, "ok": bool(r["ok"]),
                         "eff_contacts_reoptimized": reopt,
                         "change_vs_base_pct": (reopt / base_contacts - 1.0) * 100.0 if r["ok"] else np.nan,
                         "eff_contacts_fixed_plan": fixed,
                         "regret_pct": (1.0 - fixed / reopt) * 100.0 if r["ok"] and reopt > 0 else np.nan,
                         "channels_in_plan": members})
    out["uniform"] = pd.DataFrame(uni_rows)

    ch_rows: List[Dict[str, Any]] = []
    for cid, cname in names.items():
        for s in shocks:
            if abs(float(s)) < 1e-12:
                continue
            d = scale(df_clean, 1.0 + float(s), cid)
            r = _resolve(d, params)
            fixed = fixed_contacts(1.0 + float(s), cid)
            if r["ok"]:
                cur_set = plan_set(r)
                scenario_sets.append(cur_set)
                reopt = float(r["total_eff_contacts"])
                s_df = r["channel_summary"]
                sp = float(s_df.loc[s_df["channel_id"] == cid, "spend_kzt"].iloc[0])
            else:
                cur_set, reopt, sp = set(), np.nan, np.nan
            ch_rows.append({"channel": cname, "shock_pct": float(s) * 100.0, "ok": bool(r["ok"]),
                            "channel_spend_kzt": sp,
                            "in_plan": bool(cid in cur_set),
                            "plan_changed": bool(cur_set != base_set),
                            "eff_contacts_reoptimized": reopt,
                            "change_vs_base_pct": (reopt / base_contacts - 1.0) * 100.0 if r["ok"] else np.nan,
                            "eff_contacts_fixed_plan": fixed,
                            "regret_pct": (1.0 - fixed / reopt) * 100.0 if r["ok"] and reopt > 0 else np.nan})
    out["by_channel"] = pd.DataFrame(ch_rows)

    core = set.intersection(*scenario_sets) if scenario_sets else set()
    union = set.union(*scenario_sets) if scenario_sets else set()
    out["core_channels"] = [names[c] for c in names if c in core]
    out["fragile_channels"] = [names[c] for c in names if c in base_set and c not in core]
    out["entering_channels"] = [names[c] for c in names if c in union and c not in base_set]
    out["notes"].append(
        "Ядро плана (каналы во всех сценариях): " + (", ".join(out["core_channels"]) or "нет") + ". "
        "Неустойчивые (выпадают при каком-то сдвиге ставок): " + (", ".join(out["fragile_channels"]) or "нет") + ". "
        "Могут войти при сдвиге: " + (", ".join(out["entering_channels"]) or "нет") + ".")
    return out


# --------------------------------------------------------------------------------------
# 5. Excel export
# --------------------------------------------------------------------------------------

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")


def _py(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, (list, tuple, dict, set)):
        return str(v)
    if isinstance(v, (int, str)):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _number_format(col: str) -> Optional[str]:
    name = col.lower()
    if "shadow" in name:
        return "0.000000"
    if "pct" in name or "share" in name or "attention" in name or "slope" in name:
        return "0.00"
    if "cpm" in name:
        return "#,##0.0"
    if name in ("tier",):
        return "0"
    if any(k in name for k in ("kzt", "contacts", "lhs", "rhs", "slack", "spend", "budget")):
        return "#,##0.00"
    return None


def _write_table(ws: Any, df: pd.DataFrame, start_row: int) -> int:
    for j, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=j, value=str(col))
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
        for j, col in enumerate(df.columns, start=1):
            cell = ws.cell(row=i, column=j, value=_py(row[col]))
            fmt = _number_format(str(col))
            if fmt and isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                cell.number_format = fmt
    return start_row + len(df) + 1


def _write_lines(ws: Any, lines: List[Tuple[str, Any]], start_row: int) -> int:
    row = start_row
    for key, value in lines:
        ws.cell(row=row, column=1, value=str(key)).font = Font(bold=True)
        ws.cell(row=row, column=2, value=_py(value))
        row += 1
    return row


def _autosize(ws: Any) -> None:
    widths: Dict[int, int] = {}
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is None:
                continue
            widths[cell.column] = max(widths.get(cell.column, 0), len(str(cell.value)))
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = min(max(10, w + 2), 60)


def export_excel_bytes(df_clean: pd.DataFrame,
                       opt_result: Dict[str, Any],
                       baseline_df: Union[pd.DataFrame, Dict[str, Any], None],
                       constraints_df: Optional[pd.DataFrame],
                       meta: Optional[Dict[str, Any]] = None) -> bytes:
    """Build an .xlsx in memory with sheets: Итог по каналам, По ступеням, Сравнение, Ограничения.

    baseline_df may be the DataFrame "summary" or the whole dict returned by compare_with_baseline.
    """
    meta = dict(meta or {})
    wb = Workbook()

    # ---- sheet 1: channel summary --------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Итог по каналам"
    ws1.cell(row=1, column=1, value="Оптимизация рекламного бюджета (LP / MILP — Operations Research, не ML)").font = \
        Font(bold=True, size=13)
    lines: List[Tuple[str, Any]] = [(str(k), v) for k, v in meta.items()]
    if opt_result:
        lines += [("Статус", opt_result.get("status")), ("Режим", opt_result.get("mode")),
                  ("Расход, ₸", opt_result.get("total_spend")),
                  ("Эффективные контакты", opt_result.get("total_eff_contacts")),
                  ("Предельный Eff CPM, ₸", opt_result.get("marginal_eff_cpm")),
                  ("Сообщение", opt_result.get("message"))]
        for w in opt_result.get("warnings", []) or []:
            lines.append(("Предупреждение", w))
        if opt_result.get("dual_note"):
            lines.append(("Теневые цены", opt_result.get("dual_note")))
    row = _write_lines(ws1, lines, 3) + 1
    summary = opt_result.get("channel_summary") if opt_result else None
    if isinstance(summary, pd.DataFrame) and len(summary):
        row = _write_table(ws1, summary, row)
    ws1.freeze_panes = "A3"

    # ---- sheet 2: tiers -------------------------------------------------------------------
    ws2 = wb.create_sheet("По ступеням")
    alloc = opt_result.get("allocation") if opt_result else None
    if isinstance(alloc, pd.DataFrame) and len(alloc):
        table = alloc.copy()
        if isinstance(df_clean, pd.DataFrame) and "notes" in df_clean.columns:
            extra = df_clean[["channel_id", "tier", "notes"]].copy()
            extra["tier"] = pd.to_numeric(extra["tier"], errors="coerce")
            table = table.merge(extra, on=["channel_id", "tier"], how="left")
        _write_table(ws2, table, 1)
        ws2.freeze_panes = "D2"
    else:
        ws2.cell(row=1, column=1, value="Нет распределения: " + str((opt_result or {}).get("message", "")))

    # ---- sheet 3: comparison --------------------------------------------------------------
    ws3 = wb.create_sheet("Сравнение")
    summary_df: Optional[pd.DataFrame] = None
    by_channel: Optional[pd.DataFrame] = None
    notes: List[str] = []
    if isinstance(baseline_df, dict):
        summary_df = baseline_df.get("summary")
        by_channel = baseline_df.get("by_channel")
        notes = list(baseline_df.get("notes", []) or [])
    elif isinstance(baseline_df, pd.DataFrame):
        summary_df = baseline_df
    row = 1
    if isinstance(summary_df, pd.DataFrame) and len(summary_df):
        row = _write_table(ws3, summary_df, row) + 1
    if isinstance(by_channel, pd.DataFrame) and len(by_channel):
        row = _write_table(ws3, by_channel, row) + 1
    for note in notes:
        ws3.cell(row=row, column=1, value=note)
        row += 1
    if row == 1:
        ws3.cell(row=1, column=1, value="Сравнение не рассчитано.")

    # ---- sheet 4: constraints -------------------------------------------------------------
    ws4 = wb.create_sheet("Ограничения")
    if isinstance(constraints_df, pd.DataFrame) and len(constraints_df):
        nxt = _write_table(ws4, constraints_df, 1)
        if opt_result and opt_result.get("dual_note"):
            ws4.cell(row=nxt + 1, column=1, value=opt_result["dual_note"])
        ws4.freeze_panes = "A2"
    else:
        ws4.cell(row=1, column=1, value="Нет таблицы ограничений.")

    for ws in (ws1, ws2, ws3, ws4):
        _autosize(ws)

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
