"""app.py - Streamlit-интерфейс almaty-media-opt (этап 3 из 5).

Вся математика (валидация, НДС и комиссия, LP/MILP, аналитика, Excel) живёт в core/.
Здесь только ввод параметров, вызовы функций core и отображение результата.
LP/MILP - методы Operations Research (scipy.optimize, HiGHS), а не машинное обучение.

Запуск: streamlit run app.py
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.analytics import (
    build_budget_curve,
    compare_with_baseline,
    explain_decisions,
    export_excel_bytes,
    stress_test_prices,
)
from core.solver import solve_budget
from core.validator import (
    SEG_PREFIX,
    compute_media_budget,
    compute_total_invoice,
    invoice_breakdown,
    load_dataset,
    validate_dataset,
)

# --------------------------------------------------------------------------------------
# Константы
# --------------------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
PRESET_PATH = APP_DIR / "data" / "almaty_2026.csv"
PRESET_NAME = "Пресет Алматы 2026"

MODE_NET = "Чистый медиабюджет"
MODE_FULL = "Полная смета (вкл. комиссию агентства и НДС)"
KIND_SHARE = "Доля, %"
KIND_CONTACTS = "Контакты, тыс."

BUDGET_MIN = 10_000
BUDGET_MAX = 1_000_000_000

DEFAULTS: Dict[str, Any] = {
    "budget_mode": MODE_NET,
    "budget_total": 1_500_000,
    "creative_kzt": 0,
    "account_kzt": 0,
    "agency_fee_pct": 14.0,
    "vat_pct": 16.0,
    "max_share_pct": 100,
    "seg_kind": KIND_SHARE,
}

# колонки, которые пользователь может менять в таблице
EDITABLE_COLS = ["unit_cost_kzt", "attention_factor", "cap_kzt", "min_spend_kzt", "current_spend_kzt"]
# колонки, которые видны в редакторе
EDITOR_COLS = ["channel", "tier", "cost_type", "unit_cost_kzt", "attention_factor", "cap_kzt",
               "min_spend_kzt", "step_size_kzt", "current_spend_kzt", "data_status"]

STATUS_LABELS = {
    "anchored_base": "🟢 Подтверждённая база 2026",
    "assumption_saturation": "🟠 Допущение модели",
    "assumption": "🟠 Допущение модели",
    "user_input": "🟣 Введено вручную",
}
MANUAL_LABEL = "🟣 Введено вручную"

INK = "#1f2933"
ACCENT = "#0b6e8a"
MUTED = "#9aa5b1"
WARM = "#c2570c"
PLOT_SEPARATORS = ", \u00a0"  # десятичная запятая, неразрывный пробел между разрядами
NBSP = "\u00a0"


# --------------------------------------------------------------------------------------
# Форматирование
# --------------------------------------------------------------------------------------

def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fmt_int(x: Any) -> str:
    return f"{float(x):,.0f}".replace(",", NBSP) if _finite(x) else "—"


def fmt_kzt(x: Any) -> str:
    return f"{fmt_int(x)}{NBSP}₸" if _finite(x) else "—"


def fmt_dec(x: Any, digits: int = 1, signed: bool = False) -> str:
    if not _finite(x):
        return "—"
    text = f"{float(x):+,.{digits}f}" if signed else f"{float(x):,.{digits}f}"
    return text.replace(",", NBSP).replace(".", ",")


def fmt_num(x: Any) -> str:
    """Число для таблицы ограничений: единицы в строках разные (тенге, доли, контакты)."""
    if not _finite(x):
        return "—"
    value = float(x)
    if abs(value) >= 1000:
        return fmt_int(value)
    if abs(value) >= 1:
        return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{value:.4g}".replace(".", ",")


def short_name(name: str) -> str:
    return str(name).split(" (")[0]


def seg_label(col: str) -> str:
    raw = col[len(SEG_PREFIX):] if col.startswith(SEG_PREFIX) else col
    parts = raw.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}–{parts[1]} лет"
    if len(parts) == 2 and parts[0].isdigit() and parts[1] == "plus":
        return f"{parts[0]}+ лет"
    return raw.replace("_", " ")


def bullets(lines: List[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def dedupe(lines: List[str]) -> List[str]:
    return list(dict.fromkeys(str(x) for x in lines if str(x).strip()))


# --------------------------------------------------------------------------------------
# Кэшируемые обёртки над core (само ядро не меняется)
# --------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_preset() -> pd.DataFrame:
    return load_dataset(str(PRESET_PATH))


@st.cache_data(show_spinner=False, max_entries=32)
def cached_solve(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                 share: float, kind: str, force_mode: str = "auto") -> Dict[str, Any]:
    return solve_budget(df_clean, seg_cols, net, seg_mins=seg_mins, max_channel_share=share,
                        force_mode=force_mode, seg_mins_kind=kind)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_compare(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                   share: float, kind: str) -> Dict[str, Any]:
    res = solve_budget(df_clean, seg_cols, net, seg_mins=seg_mins, max_channel_share=share,
                       force_mode="auto", seg_mins_kind=kind)
    return compare_with_baseline(df_clean, res, net)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_marginal(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                    share: float, kind: str) -> Dict[str, Any]:
    """Предельный Eff CPM следующих 1 000 ₸: двойственная оценка (LP) или конечная разность (MILP)."""
    curve = build_budget_curve(df_clean, seg_cols, float(net), float(net) + 1000.0, n_points=2,
                               seg_mins=seg_mins, max_channel_share=share, force_mode="auto",
                               seg_mins_kind=kind)
    row = curve.iloc[0]
    value = float(row["marginal_eff_cpm"]) if _finite(row["marginal_eff_cpm"]) else None
    return {"value": value, "source": str(row["marginal_source"])}


@st.cache_data(show_spinner=False, max_entries=16)
def cached_curve(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                 share: float, kind: str) -> pd.DataFrame:
    b_min = max(0.2 * float(net), 10_000.0)
    b_max = 2.5 * float(net)
    return build_budget_curve(df_clean, seg_cols, b_min, b_max, n_points=25, seg_mins=seg_mins,
                              max_channel_share=share, force_mode="auto", seg_mins_kind=kind)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_explain(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                   share: float, kind: str) -> List[str]:
    res = solve_budget(df_clean, seg_cols, net, seg_mins=seg_mins, max_channel_share=share,
                       force_mode="auto", seg_mins_kind=kind)
    return explain_decisions(df_clean, res, verify=True)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_stress(df_clean: pd.DataFrame, seg_cols: List[str], net: float, seg_mins: Dict[str, float],
                  share: float, kind: str) -> Dict[str, Any]:
    return stress_test_prices(df_clean, seg_cols, net, shocks=(-0.20, -0.10, 0.0, 0.10, 0.20),
                              seg_mins=seg_mins, max_channel_share=share, force_mode="auto",
                              seg_mins_kind=kind)


# --------------------------------------------------------------------------------------
# Состояние и колбэки
# --------------------------------------------------------------------------------------

def init_state() -> None:
    if "base_df" not in st.session_state:
        st.session_state["base_df"] = load_preset()
        st.session_state["source_label"] = PRESET_NAME
        st.session_state["editor_ver"] = 0
        st.session_state["uploader_ver"] = 0
        st.session_state["upload_report"] = None
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def _zero_segment_minimums() -> None:
    for key in [k for k in st.session_state.keys() if str(k).startswith("segmin_")]:
        st.session_state[key] = 0


def reset_to_preset() -> None:
    """Кнопка «Сбросить»: таблица каналов, загруженный файл и все параметры боковой панели."""
    st.session_state["base_df"] = load_preset()
    st.session_state["source_label"] = PRESET_NAME
    st.session_state["editor_ver"] += 1
    st.session_state["uploader_ver"] += 1
    st.session_state["upload_report"] = None
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    _zero_segment_minimums()


def apply_min_budget(min_net: float) -> None:
    """Поставить в боковую панель бюджет, при котором задача разрешима (пересчёт медиа -> смета)."""
    media = math.ceil(float(min_net) + 1.0)
    full = st.session_state["budget_mode"] == MODE_FULL
    total = compute_total_invoice(
        media, full,
        creative_kzt=float(st.session_state["creative_kzt"]),
        account_kzt=float(st.session_state["account_kzt"]),
        agency_fee=float(st.session_state["agency_fee_pct"]) / 100.0,
        vat_rate=float(st.session_state["vat_pct"]) / 100.0,
    )
    st.session_state["budget_total"] = int(min(max(math.ceil(total), BUDGET_MIN), BUDGET_MAX))


def read_uploaded_csv(raw: bytes) -> pd.DataFrame:
    """CSV в UTF-8 (с BOM или без) или cp1251; Excel-вариант с «;» и десятичной запятой тоже читается."""
    text: Optional[str] = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        raise ValueError("файл пустой или не в кодировке UTF-8 / cp1251")
    first_line = text.splitlines()[0]
    semicolon = first_line.count(";") > first_line.count(",")
    df = pd.read_csv(io.StringIO(text), sep=";" if semicolon else ",", decimal="," if semicolon else ".")
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    return df


def on_upload() -> None:
    """Колбэк загрузчика: проверяет файл тем же validate_dataset и принимает его, только если ошибок нет."""
    uploaded = st.session_state.get(f"uploader_{st.session_state['uploader_ver']}")
    if uploaded is None:
        return
    report: Dict[str, Any] = {"name": uploaded.name, "ok": False, "errors": [], "warnings": []}
    try:
        df = read_uploaded_csv(uploaded.getvalue())
    except Exception as exc:  # noqa: BLE001 - любая ошибка чтения показывается человеку
        report["errors"] = [f"Не удалось прочитать CSV: {exc}."]
        st.session_state["upload_report"] = report
        return
    # структура проверяется на нейтральном бюджете: параметры боковой панели здесь ни при чём
    val = validate_dataset(df, 1_500_000.0, None, False)
    report["errors"] = list(val["errors"])
    report["warnings"] = list(val["warnings"])
    if val["ok"]:
        new_base = val["df_clean"].drop(columns=["eff_slope"], errors="ignore").reset_index(drop=True)
        st.session_state["base_df"] = new_base
        st.session_state["source_label"] = f"Загружено: {uploaded.name}"
        st.session_state["editor_ver"] += 1
        _zero_segment_minimums()
        report["ok"] = True
    st.session_state["upload_report"] = report


# --------------------------------------------------------------------------------------
# Правки таблицы каналов
# --------------------------------------------------------------------------------------

def sync_channel_level(work: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """min_spend_kzt - настройка канала, а не ступени. Если пользователь изменил её в любой строке канала,
    значение переносится на все ступени (при нескольких разных правках побеждает ступень с меньшим номером)."""
    out = work.copy()
    cur = pd.to_numeric(out["min_spend_kzt"], errors="coerce").to_numpy(dtype=float)
    ref = pd.to_numeric(base["min_spend_kzt"], errors="coerce").to_numpy(dtype=float)
    tier = pd.to_numeric(out["tier"], errors="coerce").to_numpy(dtype=float)
    changed = ~np.isclose(cur, ref, rtol=0.0, atol=1e-9, equal_nan=True)
    new = cur.copy()
    channel_ids = out["channel_id"].to_numpy()
    for cid in pd.unique(channel_ids):
        idx = np.flatnonzero(channel_ids == cid)
        edited = idx[changed[idx]]
        if len(edited) == 0:
            continue
        pick = edited[int(np.nanargmin(tier[edited]))] if np.isfinite(tier[edited]).any() else edited[0]
        new[idx] = cur[pick]
    out["min_spend_kzt"] = new
    return out


def manual_mask(work: pd.DataFrame, base: pd.DataFrame) -> np.ndarray:
    """Строки, где пользователь поменял хотя бы одно редактируемое значение относительно исходной таблицы."""
    mask = np.zeros(len(work), dtype=bool)
    for col in EDITABLE_COLS:
        cur = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
        ref = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=float)
        mask |= ~np.isclose(cur, ref, rtol=1e-12, atol=1e-9, equal_nan=True)
    return mask


def render_editor(base_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    base = base_df.reset_index(drop=True)
    view = base[EDITOR_COLS].copy()
    view["data_status"] = view["data_status"].map(lambda s: STATUS_LABELS.get(str(s), str(s)))
    view = view.rename(columns={"data_status": "status_label"})
    cfg = {
        "channel": st.column_config.TextColumn("Канал", width="medium"),
        "tier": st.column_config.NumberColumn("Ступень", format="%d", width="small",
                                              help="Ступень насыщения: чем выше номер, тем дороже и меньше ёмкость."),
        "cost_type": st.column_config.TextColumn("Тип цены", width="small",
                                                 help="CPM — цена за 1000 показов. PACKAGE — цена пакета, "
                                                      "CPM-эквивалент задан отдельно."),
        "unit_cost_kzt": st.column_config.NumberColumn("Ставка, ₸ за 1000", min_value=0.0, format="%.1f",
                                                       help="CPM или CPM-эквивалент. Можно менять."),
        "attention_factor": st.column_config.NumberColumn("attention_factor", min_value=0.0, format="%.2f",
                                                          help="Доля показов, которая реально замечена (допущение)."),
        "cap_kzt": st.column_config.NumberColumn("Ёмкость ступени, ₸", min_value=0.0, format="localized",
                                                 help="Сколько денег канал «переваривает» по этой ставке (допущение)."),
        "min_spend_kzt": st.column_config.NumberColumn("Минимум канала, ₸", min_value=0.0, format="localized",
                                                       help="Канал берут либо с этой суммы, либо совсем нет. "
                                                            "Один на канал: правка в любой строке канала "
                                                            "применяется ко всем его ступеням."),
        "step_size_kzt": st.column_config.NumberColumn("Шаг размещения, ₸", format="localized",
                                                       help="Траты кратны этой сумме (сутки LED, сторона билборда)."),
        "current_spend_kzt": st.column_config.NumberColumn("Сейчас тратите, ₸", min_value=0.0, format="localized",
                                                           help="Ваш текущий план. Ступени заполняются с первой."),
        "status_label": st.column_config.TextColumn("Статус данных", width="medium"),
    }
    edited = st.data_editor(
        view,
        key=f"editor_{st.session_state['editor_ver']}",
        hide_index=True,
        num_rows="fixed",
        disabled=["channel", "tier", "cost_type", "step_size_kzt", "status_label"],
        column_config=cfg,
        width="stretch",
        height=int(min(35 * (len(view) + 1) + 3, 640)),
    )
    work = base.copy()
    for col in EDITABLE_COLS:
        work[col] = pd.to_numeric(edited[col], errors="coerce").to_numpy(dtype=float)
    work = sync_channel_level(work, base)
    mask = manual_mask(work, base)
    st.session_state["work_df"] = work
    return work, mask


# --------------------------------------------------------------------------------------
# Боковая панель
# --------------------------------------------------------------------------------------

def render_sidebar(base_df: pd.DataFrame) -> Dict[str, Any]:
    seg_cols = [c for c in base_df.columns if str(c).startswith(SEG_PREFIX)]
    with st.sidebar:
        st.header("Параметры плана")

        st.subheader("Бюджет")
        mode = st.radio("Что вы вводите", [MODE_NET, MODE_FULL], key="budget_mode",
                        help="«Чистый медиабюджет» — вся сумма идёт в показы. «Полная смета» — вы вводите "
                             "итоговую сумму к оплате, из неё вычитаются креативы, ведение, комиссия и НДС.")
        full = mode == MODE_FULL
        st.number_input("Смета целиком, ₸" if full else "Медиабюджет, ₸", min_value=BUDGET_MIN,
                        max_value=BUDGET_MAX, step=50_000, format="%d", key="budget_total")
        with st.expander("Креативы, ведение, комиссия, НДС", expanded=full):
            if not full:
                st.caption("Нужны только в режиме «Полная смета».")
            st.number_input("Креативы, ₸", min_value=0, step=10_000, format="%d", key="creative_kzt",
                            disabled=not full)
            st.number_input("Ведение кампании, ₸", min_value=0, step=10_000, format="%d", key="account_kzt",
                            disabled=not full)
            st.number_input("Комиссия агентства, % от медиа", min_value=0.0, max_value=100.0, step=0.5,
                            format="%.1f", key="agency_fee_pct", disabled=not full)
            st.number_input("НДС, % (с 1 января 2026 — 16%)", min_value=0.0, max_value=100.0, step=0.5,
                            format="%.1f", key="vat_pct", disabled=not full)

        budget = float(st.session_state["budget_total"])
        creative = float(st.session_state["creative_kzt"])
        account = float(st.session_state["account_kzt"])
        fee = float(st.session_state["agency_fee_pct"]) / 100.0
        vat = float(st.session_state["vat_pct"]) / 100.0
        net: Optional[float] = None
        net_error: Optional[str] = None
        try:
            net = compute_media_budget(budget, full, creative_kzt=creative, account_kzt=account,
                                       agency_fee=fee, vat_rate=vat)
        except ValueError as exc:
            net_error = str(exc)

        with st.container(border=True):
            if net_error:
                st.error(net_error)
            else:
                st.metric("До рекламы дойдёт", fmt_kzt(net),
                          help="Сумма, которая пойдёт в показы после вычета креативов, ведения, комиссии и НДС.")
                if full and budget > 0:
                    st.caption(f"{fmt_dec(net / budget * 100.0, 1)}% сметы. Остальное — креативы, ведение, "
                               "комиссия агентства и НДС (НДС начисляется и на комиссию).")
                    parts = invoice_breakdown(net, creative, account, fee, vat)
                    names = {"media": "Медиа (в рекламу)", "creative": "Креативы", "account": "Ведение",
                             "commission": "Комиссия агентства", "vat_base": "База для НДС", "vat": "НДС",
                             "total": "Итого по смете"}
                    with st.expander("Из чего состоит смета"):
                        st.table(pd.DataFrame({"₸": [fmt_int(parts[k]) for k in names]},
                                              index=[names[k] for k in names]))
                else:
                    st.caption("Вся сумма идёт в рекламу. Комиссия агентства и НДС в этот расчёт не входят.")

        st.subheader("Ограничения")
        st.slider("Макс. доля одного канала", min_value=30, max_value=100, step=5, format="%d%%",
                  key="max_share_pct",
                  help="30% — бюджет придётся разделить минимум на четыре канала. 100% — ограничения нет.")

        seg_mins: Dict[str, float] = {}
        kind = "share"
        with st.expander("Минимальные охваты по сегментам"):
            st.radio("Как задавать минимум", [KIND_SHARE, KIND_CONTACTS], horizontal=True, key="seg_kind",
                     help="«Доля» — какая часть всех эффективных контактов должна попасть в сегмент. "
                          "«Контакты» — абсолютное число эффективных контактов в сегменте.")
            kind = "share" if st.session_state["seg_kind"] == KIND_SHARE else "contacts"
            st.caption("0 — без ограничения.")
            for col in seg_cols:
                if kind == "share":
                    best = float(pd.to_numeric(base_df[col], errors="coerce").max())
                    key = f"segmin_share_{col}"
                    st.session_state.setdefault(key, 0)
                    pct = st.slider(seg_label(col), min_value=0, max_value=100, step=5, format="%d%%", key=key,
                                    help=f"Максимальная доля сегмента в одном канале таблицы — {best:.0%}.")
                    if pct > 0:
                        seg_mins[col] = pct / 100.0
                else:
                    key = f"segmin_k_{col}"
                    st.session_state.setdefault(key, 0)
                    thousands = st.number_input(f"{seg_label(col)}, тыс. эфф. контактов", min_value=0, step=100,
                                                format="%d", key=key)
                    if thousands > 0:
                        seg_mins[col] = float(thousands) * 1000.0

        st.divider()
        st.caption(f"Данные: {st.session_state['source_label']}")
        st.button("Сбросить к пресету Алматы 2026", on_click=reset_to_preset, width="stretch")

    return {
        "budget": budget, "include": full, "creative": creative, "account": account, "fee": fee, "vat": vat,
        "net": net, "net_error": net_error, "share": float(st.session_state["max_share_pct"]) / 100.0,
        "seg_mins": seg_mins, "kind": kind, "seg_cols": seg_cols,
    }


# --------------------------------------------------------------------------------------
# Расчёт: только вызовы core
# --------------------------------------------------------------------------------------

def run_pipeline(work_df: pd.DataFrame, p: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"val": None, "res": None, "cmp": None, "marginal": None, "args": None}
    if p["net_error"]:
        return out
    # validate_dataset проверяет seg_mins как доли 0..1, поэтому для абсолютных контактов минимумы
    # проверяет сам солвер (с диагностикой и минимальным бюджетом)
    val = validate_dataset(
        work_df, p["budget"], p["seg_mins"] if p["kind"] == "share" else None,
        include_vat_and_fee=p["include"], vat_rate=p["vat"], agency_fee=p["fee"],
        creative_kzt=p["creative"], account_kzt=p["account"],
    )
    out["val"] = val
    if not val["ok"]:
        return out
    args = (val["df_clean"], val["segment_cols"], float(val["net_media_budget"]), dict(p["seg_mins"]),
            float(p["share"]), p["kind"])
    out["args"] = args
    with st.spinner("Ищу оптимальное распределение…"):
        res = cached_solve(*args)
        out["res"] = res
        if res["ok"]:
            out["cmp"] = cached_compare(*args)
            out["marginal"] = cached_marginal(*args)
    return out


def is_open(tab: Any) -> bool:
    return bool(getattr(tab, "open", True))


# --------------------------------------------------------------------------------------
# Вкладка 1: Планировщик
# --------------------------------------------------------------------------------------

def render_kpis(res: Dict[str, Any], cmp_: Optional[Dict[str, Any]], marginal: Optional[Dict[str, Any]]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    eff = float(res["total_eff_contacts"])
    spend = float(res["total_spend"])
    c1.metric("Итого эффективных контактов", fmt_int(eff), border=True,
              help="Показы с поправкой на внимание: 1 000 показов при attention_factor 0,6 дают 600 эффективных контактов.")
    blended = spend / eff * 1000.0 if eff > 0 else None
    c2.metric("Смешанный Eff CPM (₸)", fmt_dec(blended, 1), border=True,
              help="Сколько тенге в среднем стоят 1 000 эффективных контактов всего плана. Меньше — лучше.")

    uplift = cmp_.get("uplift_vs_current_pct") if cmp_ else None
    uplift_help = "Заполните колонку «Сейчас тратите» в таблице ниже, чтобы увидеть сравнение с вашим планом."
    if _finite(uplift):
        uplift_help = "Насколько оптимум даёт больше эффективных контактов, чем ваш текущий план при тех же правилах."
        rows = cmp_["summary"]
        cur = rows[rows["scenario"].astype(str).str.startswith("Текущие")]
        if len(cur) and _finite(cur["budget_saved_kzt"].iloc[0]):
            uplift_help += (f" Те же контакты, что даёт текущий план, можно получить за "
                            f"{fmt_kzt(cur['budget_to_match_kzt'].iloc[0])}: экономия {fmt_kzt(cur['budget_saved_kzt'].iloc[0])}.")
    c3.metric("Прирост vs мой текущий план (%)", f"{fmt_dec(uplift, 1, signed=True)}%" if _finite(uplift) else "—",
              border=True, help=uplift_help)

    value = marginal["value"] if marginal else None
    source = marginal["source"] if marginal else ""
    if value is None:
        value = res.get("threshold_eff_cpm")
        marginal_help = ("Прямой оценки нет: показан порог — Eff CPM самой дорогой ступени, которая уже в плане. "
                         "Канал входит в план, если его Eff CPM ниже этого значения.")
    elif source == "dual":
        marginal_help = ("Цена 1 000 эффективных контактов за следующую вложенную тысячу тенге. "
                         "Источник: двойственная оценка LP.")
    else:
        marginal_help = ("Цена 1 000 эффективных контактов за следующую вложенную тысячу тенге. "
                         "Источник: конечная разность между бюджетом и бюджетом +1 000 ₸ "
                         "(в MILP двойственных оценок нет).")
    c4.metric("Предельный Eff CPM следующих 1 000 ₸", fmt_dec(value, 1), border=True, help=marginal_help)


def render_status(p: Dict[str, Any], out: Dict[str, Any]) -> None:
    val, res, cmp_ = out["val"], out["res"], out["cmp"]
    if p["net_error"]:
        st.warning("Расчёт остановлен: исправьте бюджет в боковой панели (причина указана под полем бюджета).")
        return
    if val is None:
        return
    if not val["ok"]:
        st.error("Данные или параметры не прошли проверку. Исправьте их — расчёт обновится сам.")
        st.markdown(bullets(val["errors"]))
        return
    if res is None:
        return
    if not res["ok"]:
        if res["status"] == "infeasible":
            st.error("Плана при таких условиях не существует: ограничения несовместны с бюджетом.")
            st.markdown(str(res["message"]).replace("\n", "\n\n"))
            min_net = res.get("min_feasible_budget")
            if _finite(min_net):
                left, right = st.columns([2, 1])
                left.metric("Минимальный медиабюджет для этих условий", fmt_kzt(min_net), border=True)
                right.button("Поставить этот бюджет", on_click=apply_min_budget, args=(float(min_net),),
                             type="primary", width="stretch")
            else:
                st.info("Подсказка: ослабьте минимумы по сегментам или лимит доли канала в боковой панели — "
                        "увеличение бюджета здесь не поможет.")
        else:
            st.error(str(res["message"]))
        if res.get("warnings"):
            with st.expander(f"Предупреждения ({len(res['warnings'])})"):
                st.markdown(bullets(list(res["warnings"])))
        return

    badges = [f":gray-badge[Статус: {res['status']}]"]
    if res["mode"] == "milp":
        badges.insert(0, ":orange-badge[:material/tune: Включён MILP]")
    else:
        badges.insert(0, ":green-badge[:material/check: Обычный LP]")
    st.markdown(" ".join(badges))
    if res["mode"] == "milp":
        with st.expander("Почему включился MILP, а не обычный LP"):
            st.markdown(
                "Если у канала есть минимальный бюджет, шаг размещения или оптовая скидка, задачу нельзя "
                "решить простым LP: канал либо не берут вовсе, либо берут не меньше минимума. "
                "Поэтому программа переключилась на точный целочисленный решатель (MILP).")
            st.markdown(bullets(list(res["milp_reasons"])))
    if res["status"] != "optimal":
        st.warning("Решатель остановился по лимиту времени: план допустим, но оптимальность не доказана.")

    summary = res["channel_summary"]
    in_plan = summary.loc[summary["in_plan"], "channel"].tolist()
    if len(in_plan) == 1 and p["share"] >= 0.999:
        st.info(f"Весь бюджет ушёл в один канал — «{short_name(in_plan[0])}»: при заданных ставках и допущениях "
                "он выигрывает у остальных. Хотите разнести риски — снизьте «Макс. долю одного канала» "
                "в боковой панели.")
    placeholders = val["df_clean"].loc[val["df_clean"]["data_status"] == "user_input", "channel"].unique().tolist()
    used_placeholders = [c for c in in_plan if c in placeholders]
    if used_placeholders:
        st.warning("В плане есть каналы с плейсхолдер-ставкой (user_input): " + "; ".join(map(short_name, used_placeholders))
                   + ". Замените CPM-эквивалент цифрой из коммерческого предложения оператора — до этого результат "
                     "по ним иллюстративен.")

    base_mismatch = [w for w in val["warnings"] if str(w).startswith("Текущие траты") and "не равны медиабюджету" in str(w)]
    for text in base_mismatch:
        st.info(text + " Показатель «Прирост vs мой текущий план» сравнивает планы на разных суммах.")
    notes = dedupe([w for w in val["warnings"] if w not in base_mismatch] + list(res["warnings"])
                   + (list(cmp_["notes"]) if cmp_ else []))
    if notes:
        with st.expander(f"Предупреждения и допущения ({len(notes)})"):
            st.markdown(bullets(notes))


def render_plan(res: Dict[str, Any]) -> None:
    st.subheader("Рекомендуемое распределение")
    summary = res["channel_summary"].sort_values("spend_kzt", ascending=False)
    view = pd.DataFrame({
        "Канал": summary["channel"].to_numpy(),
        "В плане": np.where(summary["in_plan"].to_numpy(), "да", "нет"),
        "Расход, ₸": summary["spend_kzt"].to_numpy(dtype=float),
        "Доля медиабюджета, %": summary["share_of_budget_pct"].to_numpy(dtype=float),
        "Эфф. контакты": summary["eff_contacts"].to_numpy(dtype=float),
        "Eff CPM, ₸": summary["avg_eff_cpm_kzt"].to_numpy(dtype=float),
    })
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "Расход, ₸": st.column_config.NumberColumn(format="localized"),
            "Доля медиабюджета, %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=100.0),
            "Эфф. контакты": st.column_config.NumberColumn(format="localized"),
            "Eff CPM, ₸": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    shares = res.get("segment_shares") or {}
    if shares:
        st.caption("Доли аудитории в плане: " + "; ".join(f"{seg_label(k)} — {fmt_dec(v * 100.0, 0)}%"
                                                         for k, v in shares.items())
                   + ". Доли сегментов в каналах — допущения модели.")
    alloc = res["allocation"]
    used = alloc[alloc["spend_kzt"] > 1e-9]
    if len(used):
        with st.expander("Детали по ступеням насыщения"):
            detail = pd.DataFrame({
                "Канал": used["channel"].to_numpy(), "Ступень": used["tier"].to_numpy(),
                "Расход, ₸": used["spend_kzt"].to_numpy(dtype=float),
                "Ёмкость занята, %": used["cap_used_pct"].to_numpy(dtype=float),
                "Eff CPM ступени, ₸": used["eff_cpm_kzt"].to_numpy(dtype=float),
                "Эфф. контакты": used["eff_contacts"].to_numpy(dtype=float),
            })
            st.dataframe(detail, hide_index=True, width="stretch", column_config={
                "Расход, ₸": st.column_config.NumberColumn(format="localized"),
                "Ёмкость занята, %": st.column_config.NumberColumn(format="%.0f%%"),
                "Eff CPM ступени, ₸": st.column_config.NumberColumn(format="%.1f"),
                "Эфф. контакты": st.column_config.NumberColumn(format="localized"),
            })


def render_exports(p: Dict[str, Any], out: Dict[str, Any], work_df: pd.DataFrame, mask: np.ndarray) -> None:
    val, res, cmp_ = out["val"], out["res"], out["cmp"]
    xlsx_bytes = b""
    xlsx_ok = bool(res and res["ok"])
    if xlsx_ok:
        statuses = val["df_clean"]["data_status"]
        meta: Dict[str, Any] = {
            "Источник данных": st.session_state["source_label"],
            "Режим бюджета": MODE_FULL if p["include"] else MODE_NET,
            "Введённая сумма, ₸": p["budget"],
            "Медиабюджет (идёт в рекламу), ₸": val["net_media_budget"],
            "Макс. доля одного канала": f"{p['share']:.0%}",
            "Минимумы по сегментам": ("; ".join(f"{seg_label(k)}: {v:g}" for k, v in p["seg_mins"].items())
                                      + (" (доля)" if p["kind"] == "share" else " (эфф. контактов)"))
            if p["seg_mins"] else "нет",
            "Строк с подтверждёнными ставками": int((statuses == "anchored_base").sum()),
            "Строк-допущений модели": int(statuses.isin(["assumption", "assumption_saturation"]).sum()),
            "Строк user_input (плейсхолдеры/ручной ввод)": int((statuses == "user_input").sum()),
            "Строк изменено в приложении": int(mask.sum()),
        }
        marginal = out["marginal"]
        if marginal and marginal["value"] is not None:
            how = "двойственная оценка LP" if marginal["source"] == "dual" else "конечная разность (MILP)"
            meta[f"Предельный Eff CPM следующих 1 000 ₸, ₸ ({how})"] = marginal["value"]
        if p["include"]:
            parts = invoice_breakdown(val["net_media_budget"], p["creative"], p["account"], p["fee"], p["vat"])
            meta.update({
                "Креативы, ₸": parts["creative"], "Ведение, ₸": parts["account"],
                f"Комиссия агентства ({p['fee']:.1%}), ₸": parts["commission"],
                f"НДС ({p['vat']:.1%}), ₸": parts["vat"], "Итого по смете, ₸": parts["total"],
            })
        try:
            xlsx_bytes = export_excel_bytes(val["df_clean"], res, cmp_, res["constraints"], meta)
        except Exception as exc:  # noqa: BLE001
            xlsx_ok = False
            st.error(f"Не удалось собрать Excel: {exc}")

    left, right = st.columns(2)
    left.download_button(
        "Скачать медиаплан (.xlsx)", data=xlsx_bytes, file_name="mediaplan_almaty_2026.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary",
        width="stretch", on_click="ignore", disabled=not xlsx_ok,
        help="Итог по каналам, ступени, сравнение с текущим планом и таблица ограничений.")
    csv_bytes = work_df.to_csv(index=False).encode("utf-8-sig")
    right.download_button(
        "Скачать шаблон CSV", data=csv_bytes, file_name="almaty_2026_template.csv", mime="text/csv",
        width="stretch", on_click="ignore",
        help="Текущая таблица каналов (с вашими правками) в формате, который принимает загрузчик на вкладке "
             "«Источники и честность данных».")


# --------------------------------------------------------------------------------------
# Вкладка 2: Почему такой план
# --------------------------------------------------------------------------------------

def chart_before_after(cmp_: Dict[str, Any]) -> go.Figure:
    by = cmp_["by_channel"].copy()
    by["short"] = by["channel"].map(short_name)
    by["top"] = by[["optimal_kzt", "current_kzt"]].max(axis=1)
    by = by.sort_values("top", ascending=True)
    fig = go.Figure()
    if float(by["current_kzt"].sum()) > 0:
        fig.add_bar(y=by["short"], x=by["current_kzt"], orientation="h", name="Было (current_spend)",
                    marker_color=MUTED, hovertemplate="%{y}: %{x:,.0f} ₸<extra>Было</extra>")
    fig.add_bar(y=by["short"], x=by["optimal_kzt"], orientation="h", name="Стало (оптимум)",
                marker_color=ACCENT, hovertemplate="%{y}: %{x:,.0f} ₸<extra>Стало</extra>")
    fig.add_bar(y=by["short"], x=by["equal_split_kzt"], orientation="h", name="Равное деление (ориентир)",
                marker_color="#d9a441", visible="legendonly",
                hovertemplate="%{y}: %{x:,.0f} ₸<extra>Равное деление</extra>")
    fig.update_layout(barmode="group", height=max(360, 34 * len(by) + 120), separators=PLOT_SEPARATORS,
                      xaxis_title="Расход на канал, ₸", yaxis_title=None, legend=dict(orientation="h", y=1.08),
                      margin=dict(l=10, r=10, t=40, b=10), bargap=0.25)
    return fig


def chart_budget_curve(curve: pd.DataFrame, net: float) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=curve["budget_kzt"], y=curve["total_eff_contacts"], mode="lines+markers",
                             name="Эффективные контакты", line=dict(color=ACCENT, width=3),
                             hovertemplate="Бюджет %{x:,.0f} ₸<br>%{y:,.0f} контактов<extra></extra>"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=curve["budget_kzt"], y=curve["marginal_eff_cpm"], mode="lines",
                             name="Предельный Eff CPM, ₸", line=dict(color=WARM, width=2, dash="dot"),
                             hovertemplate="Бюджет %{x:,.0f} ₸<br>Eff CPM следующей тысячи: %{y:,.1f} ₸<extra></extra>"),
                  secondary_y=True)
    fig.add_vline(x=float(net), line_dash="dash", line_color=INK, annotation_text="Ваш бюджет",
                  annotation_position="top")
    fig.update_xaxes(title_text="Медиабюджет, ₸")
    fig.update_yaxes(title_text="Эффективные контакты", secondary_y=False)
    fig.update_yaxes(title_text="Предельный Eff CPM, ₸", secondary_y=True, showgrid=False)
    fig.update_layout(height=420, separators=PLOT_SEPARATORS, legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")
    return fig


def split_card(text: str) -> Tuple[Optional[str], str]:
    if text.startswith("«") and "»:" in text:
        i = text.index("»:")
        return text[1:i], text[i + 2:].strip()
    return None, text


def render_why_tab(tab: Any, p: Dict[str, Any], out: Dict[str, Any]) -> None:
    with tab:
        res, cmp_, args = out["res"], out["cmp"], out["args"]
        if not (res and res["ok"]):
            st.info("Здесь появится объяснение, когда на вкладке «Планировщик» будет построен план.")
            return
        if not is_open(tab):
            return

        st.subheader("Было → стало")
        if cmp_ and len(cmp_["by_channel"]):
            if float(cmp_["by_channel"]["current_kzt"].sum()) <= 0:
                st.caption("Текущие траты не заданы (current_spend_kzt = 0), поэтому показан только оптимум. "
                           "Введите свой план в таблице на вкладке «Планировщик».")
            st.plotly_chart(chart_before_after(cmp_), width="stretch")
            summary = cmp_["summary"]
            if len(summary):
                table = pd.DataFrame({
                    "Сценарий": summary["scenario"].to_numpy(),
                    "Расход, ₸": summary["total_spend_kzt"].to_numpy(dtype=float),
                    "Эфф. контакты": summary["eff_contacts"].to_numpy(dtype=float),
                    "Eff CPM, ₸": summary["avg_eff_cpm_kzt"].to_numpy(dtype=float),
                    "Оптимум лучше на, %": summary["opt_gain_vs_scenario_pct"].to_numpy(dtype=float),
                    "Экономия при тех же контактах, ₸": summary["budget_saved_kzt"].to_numpy(dtype=float),
                })
                st.dataframe(table, hide_index=True, width="stretch", column_config={
                    "Расход, ₸": st.column_config.NumberColumn(format="localized"),
                    "Эфф. контакты": st.column_config.NumberColumn(format="localized"),
                    "Eff CPM, ₸": st.column_config.NumberColumn(format="%.1f"),
                    "Оптимум лучше на, %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Экономия при тех же контактах, ₸": st.column_config.NumberColumn(format="localized"),
                })
            for note in cmp_["notes"]:
                st.caption(note)

        st.subheader("Эффект от бюджета")
        with st.spinner("Строю кривую бюджета…"):
            curve = cached_curve(*args)
        st.plotly_chart(chart_budget_curve(curve, args[2]), width="stretch")
        sources = sorted({s for s in curve["marginal_source"].astype(str) if s})
        caption = ("Чем больше бюджет, тем дороже каждая следующая тысяча контактов: дешёвые ступени заканчиваются, "
                   "в план входят более дорогие. ")
        if "finite_difference" in sources:
            caption += ("Предельный Eff CPM здесь оценён конечной разностью между соседними бюджетами "
                        "(в MILP двойственных оценок нет), поэтому линия ступенчатая.")
        else:
            caption += "Предельный Eff CPM взят из двойственных оценок LP."
        st.caption(caption)

        st.subheader("Почему часть каналов получила 0 ₸")
        threshold = None
        if out["marginal"] and out["marginal"]["value"] is not None:
            threshold = out["marginal"]["value"]
        elif res.get("threshold_eff_cpm") is not None:
            threshold = res["threshold_eff_cpm"]
        intro = "Канал входит в план, когда цена 1 000 его эффективных контактов ниже планки плана"
        intro += f" (сейчас около {fmt_dec(threshold, 0)} ₸)." if threshold else "."
        st.markdown(intro + " Ниже — что должно измениться у каждого канала с 0 ₸. Условия входа проверены "
                            "повторным решением, то есть учитывают все ваши ограничения.")
        with st.spinner("Проверяю условия входа каналов…"):
            texts = cached_explain(*args)
        cols = st.columns(2)
        for i, text in enumerate(texts):
            title, body = split_card(text)
            with cols[i % 2]:
                with st.container(border=True):
                    if title:
                        st.markdown(f"**{title}**")
                    st.markdown(body)


# --------------------------------------------------------------------------------------
# Вкладка 3: Источники и честность данных
# --------------------------------------------------------------------------------------

def render_sources_tab(tab: Any, base_df: pd.DataFrame, work_df: pd.DataFrame, mask: np.ndarray) -> None:
    with tab:
        st.subheader("Свои данные")
        st.caption("Загрузите CSV с теми же колонками, что в шаблоне (кнопка «Скачать шаблон CSV» на вкладке "
                   "«Планировщик»). Файл проверяется так же, как пресет; при ошибках он не принимается.")
        st.file_uploader("CSV с каналами и ступенями насыщения", type=["csv"],
                         key=f"uploader_{st.session_state['uploader_ver']}", on_change=on_upload)
        report = st.session_state.get("upload_report")
        if report:
            if report["ok"]:
                st.success(f"Файл «{report['name']}» принят и стал рабочей таблицей.")
            else:
                st.error(f"Файл «{report['name']}» не принят — исправьте и загрузите снова.")
            if report["errors"]:
                st.markdown(bullets(report["errors"]))
            if report["warnings"]:
                with st.expander(f"Предупреждения проверки ({len(report['warnings'])})"):
                    st.markdown(bullets(report["warnings"]))
        st.caption(f"Сейчас используется: **{st.session_state['source_label']}**")

        st.subheader("Откуда каждая цифра")
        statuses = work_df["data_status"].astype(str)
        labels = np.where(mask, MANUAL_LABEL, statuses.map(lambda s: STATUS_LABELS.get(s, s)).to_numpy())
        n_conf = int((labels == STATUS_LABELS["anchored_base"]).sum())
        n_assume = int((labels == STATUS_LABELS["assumption"]).sum())
        n_manual = int((labels == MANUAL_LABEL).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Подтверждённая база 2026", n_conf, border=True,
                  help="Ставка ступени 1 с источником и датой. Ступени 2–3, attention_factor и доли сегментов — "
                       "всегда допущения.")
        c2.metric("Допущения модели", n_assume, border=True,
                  help="Ступени насыщения: ставка ступени 1 × 1,25 и × 1,6, ёмкости — не подтверждены источником.")
        c3.metric("Введено вручную", n_manual, border=True,
                  help="Строки со статусом user_input и строки, которые вы изменили в таблице.")
        if n_manual:
            st.info("Метка «Введено вручную» у LED, билборда, радио и метро в пресете означает: CPM-эквивалент — "
                    "плейсхолдер user_input, а не рыночная цифра. Замените его цифрой из коммерческого "
                    "предложения оператора.")

        table = pd.DataFrame({
            "Канал": work_df["channel"].map(short_name).to_numpy(),
            "Ступень": pd.to_numeric(work_df["tier"], errors="coerce").to_numpy(),
            "Ставка, ₸ за 1000": pd.to_numeric(work_df["unit_cost_kzt"], errors="coerce").to_numpy(dtype=float),
            "Метка": labels,
            "Источник": work_df["source"].astype(str).to_numpy(),
            "Дата источника": work_df["source_date"].astype(str).to_numpy(),
            "Изменено вами": mask,
        })
        st.dataframe(table, hide_index=True, width="stretch", height=min(35 * (len(table) + 1) + 3, 600),
                     column_config={
                         "Ставка, ₸ за 1000": st.column_config.NumberColumn(format="%.1f"),
                         "Изменено вами": st.column_config.CheckboxColumn(),
                     })

        with st.expander("Памятка: что в этих данных нельзя считать точным", expanded=True):
            st.markdown(
                "- **Охваты не суммируются.** Аудитории DataReportal Digital 2026 (Instagram 13,1 млн, "
                "Facebook 2,5 млн, TikTok 16,9 млн) и Telegram (12,5 млн MAU — оценка за 2024 год, не за 2026) "
                "пересекаются: один человек сидит в нескольких сетях. Сумма охватов каналов — это не число людей.\n"
                "- **Гендерные доли не переносятся на возраст.** Соотношение по полу из DataReportal ничего не "
                "говорит о возрастных сегментах, поэтому доли `seg_*` — допущения.\n"
                "- **У метро нет публичного прайса.** Известен только пассажиропоток (25,2 млн за январь–октябрь "
                "2026, informburo.kz, 9 ноября 2026). Ставка метро — плейсхолдер `user_input`. У LED, билборда и "
                "радио известна цена пакета или тариф, но не CPM-эквивалент: он тоже `user_input`.\n"
                "- **Кривые насыщения нигде не опубликованы.** Ступени 2–3 — это ставка ступени 1 × 1,25 и × 1,6 "
                "с допущенными ёмкостями (`assumption_saturation`). Это настройка модели, а не рыночный факт.\n"
                "- **CPC и CPL не смешиваются с CPM.** Пример: у Meta указаны клик 80–150 ₸ и лид "
                "3 000–3 500 ₸ — это другая метрика цели, в расчёт они не входят.\n"
                "- **НДС не считается дважды.** Если вы вводите ставку уже с НДС (пример из данных: билборд "
                "2x3 — 492 701 ₸ с НДС у mediaport.kz, дата не указана), не включайте режим «Полная смета» "
                "для этой суммы.\n"
                "- **Это не искусственный интеллект.** Расчёт — линейное и целочисленное программирование "
                "(Operations Research). Он находит математический оптимум для ваших цифр, но не проверяет сами цифры.")


# --------------------------------------------------------------------------------------
# Вкладка 4: Математика и проверка
# --------------------------------------------------------------------------------------

def constraints_view(cons: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Ограничение": cons["name"].astype(str).to_numpy(),
        "LHS": [fmt_num(v) for v in cons["lhs"]],
        "RHS": [fmt_num(v) for v in cons["rhs"]],
        "Slack": [fmt_num(v) for v in cons["slack"]],
        "Binding": ["да" if bool(v) else "нет" for v in cons["binding"]],
        "Shadow price": [fmt_num(v) for v in cons["shadow_price"]],
        "Что означает shadow price": cons["unit"].astype(str).to_numpy(),
    })


def render_verification(res: Dict[str, Any]) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("status", str(res["status"]), border=True)
    c2.metric("primal_obj", fmt_int(res["primal_obj"]), border=True,
              help="Эффективные контакты, которые даёт найденный план.")
    c3.metric("dual_obj", fmt_int(res["dual_obj"]) if _finite(res["dual_obj"]) else "н/д", border=True,
              help="Значение двойственной задачи. У MILP его нет.")
    gap = res["primal_dual_gap"]
    c4.metric("primal_dual_gap", f"{gap:.2e}" if _finite(gap) else "н/д", border=True,
              help="Относительная разница между прямой и двойственной задачей. У точного LP около 0.")
    viol = res["max_constraint_violation"]
    c5.metric("max_constraint_violation", f"{viol:.2e}" if _finite(viol) else "н/д", border=True,
              help="Насколько найденный план нарушает смоделированные ограничения. Должно быть около 0.")
    if res["mode"] == "milp":
        d1, d2 = st.columns(2)
        d1.metric("mip_gap", f"{res['mip_gap']:.2e}" if _finite(res.get("mip_gap")) else "н/д", border=True,
                  help="Гарантированный разрыв MILP до лучшей оценки сверху. 0 — оптимум доказан.")
        d2.metric("mip_best_bound", fmt_int(res.get("mip_best_bound")) if _finite(res.get("mip_best_bound")) else "н/д",
                  border=True, help="Лучшая оценка сверху: больше этого плана дать не может.")
    if res.get("dual_note"):
        st.caption(res["dual_note"])


def chart_stress_uniform(uniform: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=uniform["shock_pct"], y=uniform["eff_contacts_reoptimized"], mode="lines+markers",
                             name="План пересчитан", line=dict(color=ACCENT, width=3),
                             hovertemplate="Ставки %{x:+.0f}%: %{y:,.0f}<extra>Пересчитан</extra>"))
    fig.add_trace(go.Scatter(x=uniform["shock_pct"], y=uniform["eff_contacts_fixed_plan"], mode="lines+markers",
                             name="План не меняли", line=dict(color=WARM, width=2, dash="dot"),
                             hovertemplate="Ставки %{x:+.0f}%: %{y:,.0f}<extra>Не меняли</extra>"))
    fig.update_layout(height=360, separators=PLOT_SEPARATORS, xaxis_title="Сдвиг всех ставок, %",
                      yaxis_title="Эффективные контакты", legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    fig.update_xaxes(ticksuffix="%", tickvals=list(uniform["shock_pct"]))
    return fig


def chart_stress_channels(stress: Dict[str, Any], res: Dict[str, Any]) -> Optional[go.Figure]:
    by = stress["by_channel"]
    if by.empty:
        return None
    base = res["channel_summary"].set_index("channel")["spend_kzt"]
    shocks = sorted(set(float(s) for s in by["shock_pct"].unique()) | {0.0})
    data: Dict[str, List[float]] = {}
    for channel in base.index:
        row: List[float] = []
        for s in shocks:
            if s == 0.0:
                row.append(float(base[channel]))
                continue
            hit = by[(by["channel"] == channel) & np.isclose(by["shock_pct"].astype(float), s)]
            row.append(float(hit["channel_spend_kzt"].iloc[0]) if len(hit) else float("nan"))
        data[channel] = row
    z = pd.DataFrame(data, index=shocks).T
    z = z[(z.fillna(0.0) > 1e-6).any(axis=1)]
    if z.empty:
        return None
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(dtype=float), x=[f"{s:+.0f}%" if s else "0%" for s in shocks],
        y=[short_name(c) for c in z.index], colorscale="Blues", texttemplate="%{z:,.0f}", showscale=False,
        hovertemplate="%{y}, ставка %{x}: %{z:,.0f} ₸<extra></extra>"))
    fig.update_layout(height=max(260, 46 * len(z) + 110), separators=PLOT_SEPARATORS,
                      xaxis_title="Сдвиг ставки этого канала (остальные не меняются)", yaxis_title=None,
                      margin=dict(l=10, r=10, t=20, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig


def render_math_tab(tab: Any, p: Dict[str, Any], out: Dict[str, Any]) -> None:
    with tab:
        res, args = out["res"], out["args"]
        if not (res and res["ok"]):
            st.info("Проверка появится, когда на вкладке «Планировщик» будет построен план.")
            return
        if not is_open(tab):
            return

        st.subheader("Что именно считает программа")
        st.markdown("Задача — **распределить медиабюджет по ступеням насыщения каналов** так, чтобы получить "
                    "максимум эффективных контактов. Это линейное программирование (LP); когда у каналов есть "
                    "минимумы, шаги или скидки, добавляются целочисленные переменные (MILP). Обучения на данных нет.")
        st.latex(r"\max_{x}\ \sum_i s_i\,x_i,\qquad s_i=\frac{1000}{c_i}\,a_i")
        st.latex(r"\sum_i x_i \le B,\qquad \sum_{i\in C_j} x_i \le \alpha B\ \ \forall j,\qquad 0\le x_i\le u_i")
        st.latex(r"\sum_i \bigl(m_g-q_{ig}\bigr)\,s_i\,x_i \le 0\quad\text{для каждого сегмента } g")
        st.markdown(
            "$x_i$ — сколько тенге вложено в ступень $i$; $u_i$ — её ёмкость; $c_i$ — ставка (₸ за 1000); "
            "$a_i$ — attention_factor; $s_i$ — эффективных контактов на 1 ₸; $B$ — медиабюджет; "
            "$\\alpha$ — максимальная доля канала; $C_j$ — ступени канала $j$; $m_g$ — минимальная доля "
            "сегмента $g$; $q_{ig}$ — доля сегмента $g$ в ступени $i$. Если минимум задан в контактах, "
            "условие сегмента выглядит так: $\\sum_i q_{ig}\\,s_i\\,x_i \\ge M_g$.")
        with st.expander("Что добавляет MILP"):
            st.latex(r"y_j\in\{0,1\}:\quad m_j\,y_j \le \sum_{i\in C_j} x_i \le U_j\,y_j")
            st.latex(r"\sum_{i\in C_j} x_i = r_j\,n_j,\qquad n_j\in\mathbb{Z}_{\ge 0}")
            st.latex(r"x_{j,k}\ge u_{j,k}\,f_{j,k},\qquad x_{j,k+1}\le u_{j,k+1}\,f_{j,k},\qquad f_{j,k}\in\{0,1\}")
            st.markdown("Первая строка — минимальный бюджет канала $m_j$: канал выключен ($y_j=0$) или получает не "
                        "меньше минимума ($U_j$ — суммарная ёмкость канала). Вторая — шаг размещения $r_j$ "
                        "(сутки LED, сторона билборда). Третья — оптовая скидка: следующая ступень открывается "
                        "только после полного заполнения предыдущей.")

        st.subheader("Проверка найденного плана")
        render_verification(res)
        st.markdown("**Таблица ограничений**")
        cons = res["constraints"]
        if len(cons):
            st.dataframe(constraints_view(cons), hide_index=True, width="stretch")
            st.caption("Slack — запас до границы, Binding — ограничение упирается в границу, Shadow price — на сколько "
                       "выросла бы цель при ослаблении ограничения на единицу.")

        st.markdown("**Проверка двойственности (LP-релаксация)**")
        if res["mode"] == "lp":
            st.caption("План уже получен обычным LP, поэтому метрики выше и есть проверка двойственности.")
        else:
            lp = cached_solve(*args, force_mode="lp")
            if lp["ok"]:
                st.caption("Для MILP двойственных оценок нет. Чтобы всё равно проверить математику, решаем ту же "
                           "задачу как LP: без минимумов каналов, шагов и порядка ступеней. Это **не рабочий план**, "
                           "а контроль: у LP primal и dual совпадают, разрыв должен быть около нуля.")
                render_verification(lp)
                with st.expander("Ограничения и теневые цены LP-релаксации"):
                    st.dataframe(constraints_view(lp["constraints"]), hide_index=True, width="stretch")
            else:
                st.info("LP-релаксация для этих параметров не решается: " + str(lp["message"]))

        st.subheader("Стресс-тест цен ±20%")
        with st.spinner("Пересчитываю план при сдвиге ставок…"):
            stress = cached_stress(*args)
        if stress["uniform"].empty:
            for note in stress["notes"]:
                st.info(note)
        else:
            st.markdown("**Все ставки меняются одновременно**")
            st.plotly_chart(chart_stress_uniform(stress["uniform"]), width="stretch")
            regret = float(stress["uniform"]["regret_pct"].max(skipna=True))
            if _finite(regret) and regret > 0.05:
                st.caption(f"Если ставки сдвинутся, а план не пересчитывать, потеря контактов достигнет "
                           f"{fmt_dec(regret, 1)}%.")
            else:
                st.caption("При одновременном сдвиге всех ставок оптимальный набор каналов не меняется: "
                           "пересчёт плана не даёт выигрыша.")
            st.markdown("**Меняется ставка одного канала**")
            heat = chart_stress_channels(stress, res)
            if heat is not None:
                st.plotly_chart(heat, width="stretch")
                st.caption("Показаны расходы на канал в ₸ после пересчёта плана; каналы, которые не попали в план "
                           "ни при одном сдвиге, скрыты.")
            for note in stress["notes"]:
                st.markdown(note)


# --------------------------------------------------------------------------------------
# Страница
# --------------------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 1320px; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Медиаплан Алматы 2026", page_icon="📊", layout="wide",
                       initial_sidebar_state="expanded")
    inject_css()
    if not PRESET_PATH.exists():
        st.error(f"Не найден файл с данными: {PRESET_PATH}. Положите almaty_2026.csv в папку data/.")
        st.stop()
    init_state()
    base_df: pd.DataFrame = st.session_state["base_df"]
    p = render_sidebar(base_df)

    st.title("Медиаплан Алматы 2026")
    st.caption("Как разделить рекламный бюджет между каналами, чтобы получить максимум эффективных контактов. "
               "Расчёт — линейное и целочисленное программирование (Operations Research), не нейросеть и не ИИ.")
    with st.expander("Как читать результаты"):
        st.markdown(
            "- **Эффективный контакт** — показ рекламы с поправкой на внимание. 1 000 показов при "
            "attention_factor 0,6 — это 600 эффективных контактов.\n"
            "- **Eff CPM** — сколько тенге стоят 1 000 эффективных контактов: ставка ÷ attention_factor. "
            "Чем меньше, тем выгоднее канал.\n"
            "- **Предельный Eff CPM** — цена 1 000 контактов за следующую вложенную тысячу тенге. "
            "Канал, у которого Eff CPM выше этой планки, в план не попадает.\n"
            "- **Подтверждённая база** — ставки ступени 1 с источником и датой. Ступени насыщения, "
            "attention_factor и доли сегментов — допущения, их можно менять в таблице.")

    tab_plan, tab_why, tab_src, tab_math = st.tabs(
        ["Планировщик", "Почему такой план", "Источники и честность данных", "Математика и проверка"],
        on_change="rerun", key="main_tabs")

    # сначала создаём места под результаты, затем читаем таблицу (она задаёт данные для расчёта)
    with tab_plan:
        kpi_slot = st.container()
        status_slot = st.container()
        plan_slot = st.container()
        st.subheader("Исходные данные по каналам")
        st.caption("Меняйте ставки, attention_factor, ёмкость, минимум канала и текущие траты — расчёт обновится сам. "
                   "Правки хранятся, пока вы не нажмёте «Сбросить» в боковой панели.")
        work_df, mask = render_editor(base_df)
        if mask.any():
            st.caption(f"Изменено строк: {int(mask.sum())}. Эти значения помечены как «введено вручную».")
        export_slot = st.container()

    out = run_pipeline(work_df, p)

    with kpi_slot:
        if out["res"] is not None and out["res"]["ok"]:
            render_kpis(out["res"], out["cmp"], out["marginal"])
    with status_slot:
        render_status(p, out)
    with plan_slot:
        if out["res"] is not None and out["res"]["ok"]:
            render_plan(out["res"])
    with export_slot:
        render_exports(p, out, work_df, mask)

    render_why_tab(tab_why, p, out)
    render_sources_tab(tab_src, base_df, work_df, mask)
    render_math_tab(tab_math, p, out)

    st.divider()
    st.caption("Алматы, Казахстан, 2026. LP/MILP — методы Operations Research (scipy.optimize, решатель HiGHS), "
               "а не машинное обучение. Результат так же надёжен, как ставки и допущения в таблице.")


if __name__ == "__main__":
    main()
