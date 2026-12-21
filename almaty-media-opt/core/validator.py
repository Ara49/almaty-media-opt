"""core/validator.py - dataset validation and budget arithmetic for almaty-media-opt.

This is plain Operations Research tooling (LP / MILP preparation), not machine learning.

Dataset conventions (see data/almaty_2026.csv):
  * one row = one saturation tier (tier 1..n) of one channel;
  * unit_cost_kzt is the cost of one "unit of contact" (CPM-style: tenge per 1000 contacts).
    Rows with cost_type CPM / CPC / CPL must not be mixed in one dataset, because their
    effective slopes are measured in different units. PACKAGE rows (outdoor, radio, metro)
    carry a CPM-equivalent in unit_cost_kzt, which is a user_input / assumption by design;
  * effective slope  eff_slope = (1000 / unit_cost_kzt) * attention_factor
    (attention-weighted contacts per 1 tenge); it must be non-increasing with tier
    inside every channel, otherwise the problem is not concave (volume discount) and needs MILP;
  * min_spend_kzt and step_size_kzt are CHANNEL-level settings repeated on every tier row;
  * current_spend_kzt is the spend placed in this tier (tiers are filled from tier 1 upward),
    so the sum over a channel is its current channel spend;
  * seg_mins maps a segment column name to the minimal required share of total effective
    contacts that must fall into that segment (0..1).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SEG_PREFIX = "seg_"
SEG_TOLERANCE = 0.02
SEG_EXACT_EPS = 1e-6
SLOPE_REL_EPS = 1e-9

TEXT_COLUMNS = ["channel_id", "channel", "channel_group", "cost_type", "data_status", "source", "source_date"]
NUMERIC_COLUMNS = ["cap_kzt", "unit_cost_kzt", "attention_factor", "min_spend_kzt", "step_size_kzt",
                   "current_spend_kzt"]
REQUIRED_COLUMNS = ["channel_id", "channel", "channel_group", "tier", "cap_kzt", "unit_cost_kzt", "cost_type",
                    "attention_factor", "min_spend_kzt", "step_size_kzt", "current_spend_kzt", "data_status",
                    "source", "source_date"]
VALID_COST_TYPES = {"CPM", "CPC", "CPL", "PACKAGE"}
VALID_STATUSES = {"anchored_base", "assumption_saturation", "assumption", "user_input"}
CHANNEL_LEVEL_COLUMNS = ["channel", "channel_group", "cost_type", "min_spend_kzt", "step_size_kzt"]


# --------------------------------------------------------------------------------------
# Budget arithmetic (mosaic.kz reference estimate)
# --------------------------------------------------------------------------------------

def _check_rates(agency_fee: float, vat_rate: float) -> None:
    if agency_fee < 0 or vat_rate < 0:
        raise ValueError("Комиссия агентства и ставка НДС не могут быть отрицательными.")


def compute_total_invoice(media_budget: float,
                          include_overhead: bool,
                          creative_kzt: float = 0.0,
                          account_kzt: float = 0.0,
                          agency_fee: float = 0.14,
                          vat_rate: float = 0.16) -> float:
    """Total invoice from a net media budget.

    total = (media * (1 + agency_fee) + creative + account) * (1 + vat_rate)
    The agency fee is charged on media only; VAT is charged on everything, including the fee.
    With include_overhead=False the media budget is returned unchanged.
    """
    _check_rates(agency_fee, vat_rate)
    media = float(media_budget)
    if media < 0 or creative_kzt < 0 or account_kzt < 0:
        raise ValueError("Суммы бюджета, креативов и ведения не могут быть отрицательными.")
    if not include_overhead:
        return round(media, 2)
    subtotal = media * (1.0 + agency_fee) + float(creative_kzt) + float(account_kzt)
    return round(subtotal * (1.0 + vat_rate), 2)


def compute_media_budget(total_budget: float,
                         include_overhead: bool,
                         creative_kzt: float = 0.0,
                         account_kzt: float = 0.0,
                         agency_fee: float = 0.14,
                         vat_rate: float = 0.16) -> float:
    """Net media budget from a total invoice (inverse of compute_total_invoice)."""
    _check_rates(agency_fee, vat_rate)
    total = float(total_budget)
    if total < 0 or creative_kzt < 0 or account_kzt < 0:
        raise ValueError("Суммы бюджета, креативов и ведения не могут быть отрицательными.")
    if not include_overhead:
        return round(total, 2)
    subtotal = total / (1.0 + vat_rate)
    media = (subtotal - float(creative_kzt) - float(account_kzt)) / (1.0 + agency_fee)
    if media <= 0:
        raise ValueError(
            "Полная смета не покрывает креативы, ведение, комиссию и НДС: на медиа ничего не остаётся."
        )
    return round(media, 2)


def invoice_breakdown(media_budget: float,
                      creative_kzt: float = 0.0,
                      account_kzt: float = 0.0,
                      agency_fee: float = 0.14,
                      vat_rate: float = 0.16) -> Dict[str, float]:
    """Line-by-line invoice: media, creative, account, commission, VAT base, VAT, total."""
    _check_rates(agency_fee, vat_rate)
    media = float(media_budget)
    commission = media * agency_fee
    vat_base = media + float(creative_kzt) + float(account_kzt) + commission
    vat = vat_base * vat_rate
    return {
        "media": round(media, 2),
        "creative": round(float(creative_kzt), 2),
        "account": round(float(account_kzt), 2),
        "commission": round(commission, 2),
        "vat_base": round(vat_base, 2),
        "vat": round(vat, 2),
        "total": round(vat_base + vat, 2),
    }


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Read the channel CSV (UTF-8, comma separated)."""
    return pd.read_csv(path, encoding="utf-8")


def _fmt_rows(index: pd.Index) -> str:
    values = []
    for i in list(index)[:8]:
        values.append(str(int(i) + 2) if isinstance(i, (int, np.integer)) else str(i))
    tail = " и др." if len(index) > 8 else ""
    return ", ".join(values) + tail


def _money(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " ₸"


def _clean_text(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    return text if text else np.nan


# --------------------------------------------------------------------------------------
# Dataset validation
# --------------------------------------------------------------------------------------

def validate_dataset(df: pd.DataFrame,
                     budget_kzt: float,
                     seg_mins: Optional[Dict[str, float]] = None,
                     include_vat_and_fee: bool = False,
                     vat_rate: float = 0.16,
                     agency_fee: float = 0.14,
                     creative_kzt: float = 0.0,
                     account_kzt: float = 0.0) -> Dict[str, Any]:
    """Validate the channel table and prepare it for the solver.

    budget_kzt is the total invoice when include_vat_and_fee is True ("Полная смета"),
    otherwise it is the net media budget.

    Returns {"ok", "errors", "warnings", "needs_milp", "milp_reasons",
             "net_media_budget", "df_clean", "segment_cols"}.
    """
    errors: List[str] = []
    warnings: List[str] = []
    milp_reasons: List[str] = []
    result: Dict[str, Any] = {
        "ok": False,
        "errors": errors,
        "warnings": warnings,
        "needs_milp": False,
        "milp_reasons": milp_reasons,
        "net_media_budget": 0.0,
        "df_clean": pd.DataFrame(),
        "segment_cols": [],
    }

    # ---- budget ---------------------------------------------------------------------
    net_budget = 0.0
    try:
        budget = float(budget_kzt)
    except (TypeError, ValueError):
        budget = float("nan")
        errors.append("Бюджет должен быть числом.")
    if not errors:
        if not np.isfinite(budget) or budget <= 0:
            errors.append("Бюджет должен быть положительным числом.")
        else:
            try:
                net_budget = compute_media_budget(budget, include_vat_and_fee, creative_kzt, account_kzt,
                                                  agency_fee, vat_rate)
            except ValueError as exc:
                errors.append(str(exc))
    result["net_media_budget"] = float(net_budget)

    # ---- table shape ----------------------------------------------------------------
    if not isinstance(df, pd.DataFrame) or df.empty:
        errors.append("Датасет пуст или не является таблицей.")
        return result

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    seg_cols = [c for c in work.columns if c.startswith(SEG_PREFIX)]
    result["segment_cols"] = seg_cols

    missing = [c for c in REQUIRED_COLUMNS if c not in work.columns]
    if missing:
        errors.append("Нет обязательных колонок: " + ", ".join(missing) + ".")
    if not seg_cols:
        errors.append("Нет ни одной колонки с префиксом seg_ (доли сегментов аудитории).")
    if missing or not seg_cols:
        result["df_clean"] = work
        return result

    # ---- A. types, NaN, inf, negatives ----------------------------------------------
    for col in TEXT_COLUMNS:
        work[col] = work[col].map(_clean_text)
    numeric_cols = NUMERIC_COLUMNS + ["tier"] + seg_cols
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    for col in TEXT_COLUMNS + numeric_cols:
        bad = work.index[work[col].isna()]
        if len(bad):
            errors.append(f"Колонка «{col}»: пустые или нечисловые значения (строки CSV: {_fmt_rows(bad)}).")
    for col in numeric_cols:
        bad = work.index[np.isinf(work[col].to_numpy(dtype=float))]
        if len(bad):
            errors.append(f"Колонка «{col}»: бесконечные значения (строки CSV: {_fmt_rows(bad)}).")
        bad = work.index[work[col] < 0]
        if len(bad):
            errors.append(f"Колонка «{col}»: отрицательные значения недопустимы (строки CSV: {_fmt_rows(bad)}).")
    if errors:
        result["df_clean"] = work
        return result

    bad = work.index[(work["tier"] != np.floor(work["tier"])) | (work["tier"] < 1)]
    if len(bad):
        errors.append(f"Колонка «tier»: нужны целые числа 1, 2, 3, … (строки CSV: {_fmt_rows(bad)}).")
        result["df_clean"] = work
        return result
    work["tier"] = work["tier"].astype(int)

    # ---- B. domain checks -----------------------------------------------------------
    bad = work.index[~work["cost_type"].isin(VALID_COST_TYPES)]
    if len(bad):
        errors.append("cost_type должен быть одним из CPM / CPC / CPL / PACKAGE (строки CSV: "
                      + _fmt_rows(bad) + ").")
    bad = work.index[~work["data_status"].isin(VALID_STATUSES)]
    if len(bad):
        errors.append("data_status должен быть anchored_base / assumption_saturation / user_input "
                      "(строки CSV: " + _fmt_rows(bad) + ").")
    for col in ["unit_cost_kzt", "attention_factor", "cap_kzt"]:
        bad = work.index[work[col] <= 0]
        if len(bad):
            errors.append(f"Колонка «{col}» должна быть строго положительной (строки CSV: {_fmt_rows(bad)}).")
    for col in seg_cols:
        bad = work.index[work[col] > 1.0 + SEG_EXACT_EPS]
        if len(bad):
            errors.append(f"Колонка «{col}»: доля больше 1 (строки CSV: {_fmt_rows(bad)}).")

    dup = work.index[work.duplicated(subset=["channel_id", "tier"], keep=False)]
    if len(dup):
        errors.append("Повторяются пары (channel_id, tier) — строки CSV: " + _fmt_rows(dup) + ".")

    for cid, g in work.groupby("channel_id", sort=False):
        name = g["channel"].iloc[0]
        for col in CHANNEL_LEVEL_COLUMNS:
            if g[col].nunique() > 1:
                errors.append(f"Канал «{name}»: значения «{col}» различаются между ступенями, "
                              "а должны быть одинаковыми на уровне канала.")
        tiers = sorted(g["tier"].tolist())
        if tiers != list(range(1, len(tiers) + 1)):
            errors.append(f"Канал «{name}»: ступени должны идти подряд 1, 2, 3, … без пропусков "
                          f"(сейчас: {tiers}).")

    non_package = set(work.loc[work["cost_type"] != "PACKAGE", "cost_type"])
    if len(non_package) > 1:
        errors.append("В датасете смешаны метрики цены (" + ", ".join(sorted(non_package)) + "): "
                      "CPM, CPC и CPL измеряются в разных единицах, и их эффективные наклоны нельзя сравнивать. "
                      "Приведите все ставки к одной метрике цели или оптимизируйте их отдельными датасетами.")

    if errors:
        result["df_clean"] = work
        return result

    # ---- C. derived checks ----------------------------------------------------------
    order = {cid: i for i, cid in enumerate(work["channel_id"].drop_duplicates())}
    work["_ord"] = work["channel_id"].map(order)
    work = work.sort_values(["_ord", "tier"]).drop(columns="_ord").reset_index(drop=True)

    # segment shares: normalise small deviations, reject large ones
    sums = work[seg_cols].sum(axis=1)
    dev = (sums - 1.0).abs()
    fix_mask = (dev > SEG_EXACT_EPS) & (dev <= SEG_TOLERANCE)
    bad_mask = dev > SEG_TOLERANCE
    if bad_mask.any():
        errors.append(f"Доли seg_* должны суммироваться к 1.00 (допуск ±{SEG_TOLERANCE:.2f}); "
                      f"отклонение больше допуска в строках: {_fmt_rows(work.index[bad_mask])}.")
    if fix_mask.any():
        work.loc[fix_mask, seg_cols] = work.loc[fix_mask, seg_cols].div(sums[fix_mask], axis=0)
        warnings.append("Доли seg_* в некоторых строках не давали ровно 1.00 и были автоматически нормализованы "
                        f"(строки: {_fmt_rows(work.index[fix_mask])}).")

    # effective slopes and concavity inside every channel
    work["eff_slope"] = (1000.0 / work["unit_cost_kzt"]) * work["attention_factor"]
    for cid, g in work.groupby("channel_id", sort=False):
        g = g.sort_values("tier")
        name = g["channel"].iloc[0]
        slopes = g["eff_slope"].to_numpy()
        costs = g["unit_cost_kzt"].to_numpy()
        tiers = g["tier"].to_numpy()
        for i in range(1, len(g)):
            if slopes[i] > slopes[i - 1] * (1.0 + SLOPE_REL_EPS):
                msg = (f"Канал «{name}»: на ступени {tiers[i]} цена падает с {costs[i - 1]:g} до {costs[i]:g} ₸, "
                       f"эффективная отдача растёт с {slopes[i - 1]:.3f} до {slopes[i]:.3f} контактов на 1 ₸. "
                       "Это оптовая скидка: отдача не убывает, задача перестаёт быть выпуклой "
                       "и требует целочисленного решения (MILP).")
                milp_reasons.append(msg)
                warnings.append("Нарушена вогнутость. " + msg)

    # fixed-charge / lot-size conditions
    channels = work.drop_duplicates("channel_id")
    with_min = channels.loc[channels["min_spend_kzt"] > 0, "channel"].tolist()
    with_step = channels.loc[channels["step_size_kzt"] > 0, "channel"].tolist()
    if with_min:
        milp_reasons.append("Для каналов задан минимальный бюджет (min_spend_kzt > 0): " + "; ".join(with_min)
                            + ". Канал либо не используется вовсе, либо получает не меньше минимума — "
                            "это бинарное решение, нужен MILP.")
    if with_step:
        milp_reasons.append("Для каналов задан шаг размещения (step_size_kzt > 0): " + "; ".join(with_step)
                            + ". Траты кратны пакету (сутки LED, сторона билборда, выход в эфир) — "
                            "нужны целочисленные переменные, то есть MILP.")

    # capacity vs minimum spend, per channel
    caps = work.groupby("channel_id", sort=False)["cap_kzt"].sum()
    for _, row in channels.iterrows():
        total_cap = float(caps[row["channel_id"]])
        if row["min_spend_kzt"] > total_cap + 1e-9:
            errors.append(f"Канал «{row['channel']}»: минимальный бюджет {_money(row['min_spend_kzt'])} больше "
                          f"суммарной ёмкости ступеней {_money(total_cap)}.")
        if row["step_size_kzt"] > 0:
            off = work.loc[(work["channel_id"] == row["channel_id"])
                           & (np.abs(work["cap_kzt"] / row["step_size_kzt"]
                                     - np.round(work["cap_kzt"] / row["step_size_kzt"])) > 1e-9)]
            if len(off):
                warnings.append(f"Канал «{row['channel']}»: cap_kzt не кратен шагу {_money(row['step_size_kzt'])} "
                                f"(ступени: {', '.join(map(str, off['tier'].tolist()))}).")

    # honesty flags
    if (work["data_status"].isin(["assumption_saturation", "assumption"])).any():
        n = int(work["data_status"].isin(["assumption_saturation", "assumption"]).sum())
        warnings.append(f"{n} строк(и) — редактируемые допущения (ступени насыщения), а не подтверждённые ставки. "
                        "attention_factor и доли seg_* тоже допущения.")
    user_rows = work.loc[(work["data_status"] == "user_input") & (work["tier"] == work.groupby("channel_id")["tier"]
                                                                  .transform("min"))]
    for _, row in user_rows.iterrows():
        warnings.append(f"Канал «{row['channel']}»: ставка помечена user_input (плейсхолдер) — "
                        "замените на цифру из коммерческого предложения оператора, пока результаты "
                        "по этому каналу иллюстративны.")
    pkg_anchored = work.loc[(work["cost_type"] == "PACKAGE") & (work["data_status"] == "anchored_base")]
    if len(pkg_anchored):
        warnings.append("Для PACKAGE-каналов CPM-эквивалент не может быть подтверждён прайсом пакета: "
                        "каналы " + "; ".join(pkg_anchored["channel"].unique()) + " помечены anchored_base.")
    high_anchor = work.loc[(work["tier"] >= 2) & (work["data_status"] == "anchored_base")]
    if len(high_anchor):
        warnings.append("Ступени 2+ не могут быть anchored_base — они допущения "
                        f"(строки CSV: {_fmt_rows(high_anchor.index)}).")
    tier_counts = work.groupby("channel_id")["tier"].count()
    short = [work.loc[work["channel_id"] == cid, "channel"].iloc[0] for cid in tier_counts.index
             if tier_counts[cid] != 3]
    if short:
        warnings.append("Ожидается 3 ступени насыщения на канал, иначе нарушено: " + "; ".join(short) + ".")

    # current spend
    over = work.index[work["current_spend_kzt"] > work["cap_kzt"] + 1e-9]
    if len(over):
        warnings.append("current_spend_kzt больше cap_kzt своей ступени (строки CSV: " + _fmt_rows(over)
                        + "): пересчитайте распределение по ступеням.")
    cur_by_channel = work.groupby("channel_id", sort=False)["current_spend_kzt"].sum()
    for _, row in channels.iterrows():
        cur = float(cur_by_channel[row["channel_id"]])
        if 0 < cur < row["min_spend_kzt"] - 1e-9:
            warnings.append(f"Канал «{row['channel']}»: текущие траты {_money(cur)} меньше минимума "
                            f"{_money(row['min_spend_kzt'])}.")
    cur_total = float(work["current_spend_kzt"].sum())
    if net_budget > 0 and cur_total > 0 and abs(cur_total - net_budget) > 0.01 * net_budget:
        warnings.append(f"Текущие траты {_money(cur_total)} не равны медиабюджету {_money(net_budget)}: "
                        "сравнение «как есть / оптимально» будет идти по разным базам.")

    # budget feasibility
    if net_budget > 0:
        positive_mins = channels.loc[channels["min_spend_kzt"] > 0, "min_spend_kzt"]
        if len(positive_mins) and net_budget < float(positive_mins.min()):
            warnings.append(f"Медиабюджет {_money(net_budget)} меньше самого маленького минимума канала "
                            f"({_money(float(positive_mins.min()))}): профинансировать можно только каналы без минимума.")
        total_capacity = float(work["cap_kzt"].sum())
        if total_capacity < net_budget:
            warnings.append(f"Суммарная ёмкость ступеней {_money(total_capacity)} меньше медиабюджета "
                            f"{_money(net_budget)}: часть бюджета останется нераспределённой.")

    # minimal segment shares
    if seg_mins:
        total_min = 0.0
        for key, raw in dict(seg_mins).items():
            if key not in seg_cols:
                errors.append(f"seg_mins: сегмент «{key}» не найден среди колонок {', '.join(seg_cols)}.")
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                errors.append(f"seg_mins[{key}]: значение должно быть числом от 0 до 1.")
                continue
            if not (0.0 <= value <= 1.0):
                errors.append(f"seg_mins[{key}] = {value:g}: доля должна лежать в диапазоне 0–1.")
                continue
            total_min += value
            best = float(work[key].max())
            if value > best + 1e-9:
                errors.append(f"seg_mins[{key}] = {value:.0%} недостижим: максимальная доля этого сегмента "
                              f"в любом канале — {best:.0%}.")
        if total_min > 1.0 + 1e-9:
            errors.append(f"Сумма минимальных долей сегментов {total_min:.0%} превышает 100% — "
                          "ограничения несовместны.")

    result["df_clean"] = work
    result["needs_milp"] = bool(milp_reasons)
    result["ok"] = not errors
    return result
