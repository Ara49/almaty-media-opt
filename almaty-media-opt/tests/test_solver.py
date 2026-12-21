"""tests/test_solver.py - run with `pytest tests/test_solver.py -v` or `python tests/test_solver.py`."""

from __future__ import annotations

import io
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics import (  # noqa: E402
    build_budget_curve,
    compare_with_baseline,
    explain_decisions,
    export_excel_bytes,
    stress_test_prices,
)
from core.solver import solve_budget  # noqa: E402
from core.validator import validate_dataset  # noqa: E402

CSV_PATH = ROOT / "data" / "almaty_2026.csv"


def make_df(rows: List[Dict[str, Any]], seg_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Build a solver input table. Each row: channel_id, tier, cap, slope (+ optional att, min_spend, step, seg)."""
    seg_cols = seg_cols or []
    out = []
    for r in rows:
        att = float(r.get("att", 1.0))
        rec = {
            "channel_id": r["channel_id"],
            "channel": r.get("channel", r["channel_id"]),
            "tier": r["tier"],
            "cap_kzt": float(r["cap"]),
            "unit_cost_kzt": 1000.0 * att / float(r["slope"]),
            "cost_type": r.get("cost_type", "CPM"),
            "attention_factor": att,
            "min_spend_kzt": float(r.get("min_spend", 0.0)),
            "step_size_kzt": float(r.get("step", 0.0)),
            "current_spend_kzt": float(r.get("current", 0.0)),
        }
        for s in seg_cols:
            rec[s] = float(r.get("seg", {}).get(s, 0.0))
        out.append(rec)
    return pd.DataFrame(out)


def spend_of(res: Dict[str, Any], channel_id: str, tier: Optional[int] = None) -> float:
    a = res["allocation"]
    m = a["channel_id"] == channel_id
    if tier is not None:
        m &= a["tier"] == tier
    return float(a.loc[m, "spend_kzt"].sum())


# --------------------------------------------------------------------------------------
# 1. Manual reference: 410
# --------------------------------------------------------------------------------------

def test_manual_reference_410() -> None:
    df = make_df([
        {"channel_id": "ChA", "tier": 1, "cap": 50, "slope": 5},
        {"channel_id": "ChA", "tier": 2, "cap": 50, "slope": 2},
        {"channel_id": "ChB", "tier": 1, "cap": 30, "slope": 4},
    ])
    res = solve_budget(df, [], 100.0)
    print(f"  mode={res['mode']} total={res['total_eff_contacts']!r} primal={res['primal_obj']!r} "
          f"dual={res['dual_obj']!r} gap={res['primal_dual_gap']:.3e} viol={res['max_constraint_violation']:.3e}")
    print(f"  shadow(budget)={res['shadow_price_budget']!r} marginal_eff_cpm={res['marginal_eff_cpm']!r}")
    assert res["ok"] and res["mode"] == "lp"
    assert abs(res["total_eff_contacts"] - 410.0) < 1e-9
    assert abs(res["primal_obj"] - 410.0) < 1e-9 and abs(res["dual_obj"] - 410.0) < 1e-8
    assert res["primal_dual_gap"] < 1e-8
    assert res["max_constraint_violation"] < 1e-9
    assert abs(spend_of(res, "ChA", 1) - 50) < 1e-9
    assert abs(spend_of(res, "ChA", 2) - 20) < 1e-9
    assert abs(spend_of(res, "ChB", 1) - 30) < 1e-9
    assert abs(res["shadow_price_budget"] - 2.0) < 1e-9
    assert abs(res["marginal_eff_cpm"] - 500.0) < 1e-6
    budget_row = res["constraints"].iloc[0]
    assert bool(budget_row["binding"]) and abs(budget_row["shadow_price"] - 2.0) < 1e-9
    assert list(res["constraints"].columns[:6]) == ["name", "lhs", "rhs", "slack", "binding", "shadow_price"]


# --------------------------------------------------------------------------------------
# 2. Convex discount -> automatic MILP
# --------------------------------------------------------------------------------------

def test_convex_discount_switches_to_milp() -> None:
    df = make_df([
        {"channel_id": "ChD", "tier": 1, "cap": 50, "slope": 2},
        {"channel_id": "ChD", "tier": 2, "cap": 50, "slope": 5},
    ])
    lp = solve_budget(df, [], 50.0, force_mode="lp")
    print(f"  forced LP : tier1={spend_of(lp, 'ChD', 1):.1f} tier2={spend_of(lp, 'ChD', 2):.1f} "
          f"contacts={lp['total_eff_contacts']:.1f}")
    print(f"  LP warnings: {lp['warnings']}")
    assert abs(spend_of(lp, "ChD", 2) - 50.0) < 1e-9          # pure LP wrongly takes tier 2
    assert any("нарушает" in w for w in lp["warnings"])

    auto = solve_budget(df, [], 50.0, force_mode="auto")
    print(f"  auto MILP : mode={auto['mode']} tier1={spend_of(auto, 'ChD', 1):.1f} "
          f"tier2={spend_of(auto, 'ChD', 2):.1f} contacts={auto['total_eff_contacts']:.1f}")
    print(f"  reasons   : {auto['milp_reasons']}")
    print(f"  duals     : shadow={auto['shadow_price_budget']!r} dual_obj={auto['dual_obj']!r}")
    assert auto["ok"] and auto["mode"] == "milp"
    assert spend_of(auto, "ChD", 2) < 1e-9
    assert abs(spend_of(auto, "ChD", 1) - 50.0) < 1e-9
    assert abs(auto["total_eff_contacts"] - 100.0) < 1e-9
    assert auto["shadow_price_budget"] is None and auto["marginal_eff_cpm"] is None and auto["dual_obj"] is None
    assert "MILP" in auto["dual_note"]
    assert any("Оптовая скидка" in r for r in auto["milp_reasons"])

    more = solve_budget(df, [], 80.0)                           # tier 2 only after tier 1 is full
    print(f"  B=80      : tier1={spend_of(more, 'ChD', 1):.1f} tier2={spend_of(more, 'ChD', 2):.1f}")
    assert abs(spend_of(more, "ChD", 1) - 50.0) < 1e-9 and abs(spend_of(more, "ChD", 2) - 30.0) < 1e-9
    assert abs(more["total_eff_contacts"] - 250.0) < 1e-9


# --------------------------------------------------------------------------------------
# 3. min_spend: 0 or >= 300 000, never 150 000
# --------------------------------------------------------------------------------------

def test_min_spend_never_between_zero_and_threshold() -> None:
    df = make_df([
        {"channel_id": "A", "tier": 1, "cap": 1_000_000, "slope": 3, "att": 1.5, "min_spend": 300_000},
        {"channel_id": "B", "tier": 1, "cap": 1_350_000, "slope": 4},
    ])
    lp = solve_budget(df, [], 1_500_000.0, force_mode="lp")
    a_lp = spend_of(lp, "A")
    print(f"  forced LP : A={a_lp:,.0f} B={spend_of(lp, 'B'):,.0f} contacts={lp['total_eff_contacts']:,.0f}")
    assert abs(a_lp - 150_000) < 1e-3                           # LP breaks the minimum

    res = solve_budget(df, [], 1_500_000.0)
    a = spend_of(res, "A")
    print(f"  auto MILP : mode={res['mode']} A={a:,.0f} B={spend_of(res, 'B'):,.0f} "
          f"contacts={res['total_eff_contacts']:,.0f}")
    assert res["mode"] == "milp" and res["ok"]
    assert a < 1e-6 or a >= 300_000 - 1e-6
    assert abs(a - 300_000) < 1e-3 and abs(spend_of(res, "B") - 1_200_000) < 1e-3
    assert abs(res["total_eff_contacts"] - 5_700_000) < 1e-3

    # budget too small for the minimum: channel must be switched off
    small = solve_budget(df, [], 250_000.0)
    assert spend_of(small, "A") < 1e-6
    assert abs(spend_of(small, "B") - 250_000) < 1e-3


def test_step_size_packages() -> None:
    df = make_df([
        {"channel_id": "P", "tier": 1, "cap": 1_600_000, "slope": 5, "min_spend": 400_000, "step": 400_000},
        {"channel_id": "Q", "tier": 1, "cap": 500_000, "slope": 3},
    ])
    res = solve_budget(df, [], 1_100_000.0)
    p = spend_of(res, "P")
    print(f"  P={p:,.0f} (packages={p / 400_000:.4f}) Q={spend_of(res, 'Q'):,.0f} "
          f"contacts={res['total_eff_contacts']:,.0f}")
    assert res["mode"] == "milp"
    assert abs(p - 800_000) < 1e-3 and abs(spend_of(res, "Q") - 300_000) < 1e-3
    assert abs(p / 400_000 - round(p / 400_000)) < 1e-9


def test_cpc_channel_is_excluded_with_warning() -> None:
    df = make_df([
        {"channel_id": "M", "tier": 1, "cap": 100, "slope": 4},
        {"channel_id": "C", "tier": 1, "cap": 100, "slope": 9, "cost_type": "CPC"},
    ])
    res = solve_budget(df, [], 100.0)
    print(f"  warnings: {res['warnings']}")
    assert res["ok"] and spend_of(res, "C") == 0.0 and abs(spend_of(res, "M") - 100.0) < 1e-9
    assert any("CPC" in w and "исключён" in w for w in res["warnings"])


# --------------------------------------------------------------------------------------
# 4. Infeasible segment minimum
# --------------------------------------------------------------------------------------

def _two_segment_df() -> pd.DataFrame:
    return make_df([
        {"channel_id": "Y", "tier": 1, "cap": 1_000_000, "slope": 4, "seg": {"young": 0.8, "old": 0.2}},
        {"channel_id": "Z", "tier": 1, "cap": 1_000_000, "slope": 2, "seg": {"young": 0.1, "old": 0.9}},
    ], ["young", "old"])


def test_infeasible_segment_minimum_contacts() -> None:
    df = _two_segment_df()
    res = solve_budget(df, ["young", "old"], 100_000.0, seg_mins={"young": 1_000_000}, seg_mins_kind="contacts")
    print(f"  ok={res['ok']} status={res['status']} min_feasible_budget={res['min_feasible_budget']!r}")
    print("  message:\n    " + res["message"].replace("\n", "\n    "))
    assert not res["ok"] and res["status"] == "infeasible"
    assert abs(res["min_feasible_budget"] - 312_500.0) < 1e-3        # 1e6 / (4 * 0.8)
    assert "312 500" in res["message"] and "young" in res["message"]

    at_min = solve_budget(df, ["young", "old"], res["min_feasible_budget"] * 1.0001,
                          seg_mins={"young": 1_000_000}, seg_mins_kind="contacts")
    print(f"  at min budget: ok={at_min['ok']} young contacts={at_min['segment_contacts']['young']:,.1f}")
    assert at_min["ok"] and at_min["segment_contacts"]["young"] >= 1_000_000 - 1e-3

    # unreachable at any budget (caps limit the segment)
    cap_limited = solve_budget(df, ["young", "old"], 5_000_000.0, seg_mins={"young": 50_000_000},
                               seg_mins_kind="contacts")
    print(f"  unreachable: ok={cap_limited['ok']} min_feasible_budget={cap_limited['min_feasible_budget']!r}")
    assert not cap_limited["ok"] and cap_limited["min_feasible_budget"] is None
    assert "при любом бюджете" in cap_limited["message"]


def test_infeasible_share_structural() -> None:
    res = solve_budget(_two_segment_df(), ["young", "old"], 100_000.0, seg_mins={"young": 0.95})
    print("  message: " + res["message"].replace("\n", " | "))
    assert not res["ok"] and res["status"] == "infeasible" and res["min_feasible_budget"] is None
    assert "недостижима" in res["message"]

    feasible = solve_budget(_two_segment_df(), ["young", "old"], 100_000.0, seg_mins={"young": 0.5})
    print(f"  share 50% feasible: ok={feasible['ok']} achieved={feasible['segment_shares']['young']:.4f}")
    assert feasible["ok"] and feasible["segment_shares"]["young"] >= 0.5 - 1e-9


# --------------------------------------------------------------------------------------
# 5. Real dataset
# --------------------------------------------------------------------------------------

def _real() -> Dict[str, Any]:
    df = pd.read_csv(CSV_PATH, encoding="utf-8")
    v = validate_dataset(df, 1_500_000, {}, False)
    assert v["ok"], v["errors"]
    return v


def test_real_dataset_1_5m() -> None:
    v = _real()
    assert v["needs_milp"]
    res = solve_budget(v["df_clean"], v["segment_cols"], v["net_media_budget"])
    print(f"  mode={res['mode']} status={res['status']} spend={res['total_spend']:,.0f} "
          f"eff_contacts={res['total_eff_contacts']:,.0f} mip_gap={res['mip_gap']} viol={res['max_constraint_violation']:.2e}")
    cols = ["channel", "in_plan", "spend_kzt", "share_of_budget_pct", "eff_contacts", "avg_eff_cpm_kzt"]
    print(res["channel_summary"][cols].round(1).to_string(index=False))
    assert res["ok"] and res["mode"] == "milp"
    assert res["total_spend"] <= 1_500_000 + 1e-6
    assert res["max_constraint_violation"] < 1e-6
    for _, ch in res["channel_summary"].iterrows():
        sp, mn, st = ch["spend_kzt"], ch["min_spend_kzt"], ch["step_size_kzt"]
        assert sp < 1e-6 or sp >= mn - 1e-6, (ch["channel"], sp, mn)
        if st > 0 and sp > 1e-6:
            assert abs(sp / st - round(sp / st)) < 1e-9, (ch["channel"], sp, st)
    lp = solve_budget(v["df_clean"], v["segment_cols"], v["net_media_budget"], force_mode="lp")
    print(f"  LP relaxation (ignores min_spend/step): {lp['total_eff_contacts']:,.0f}  "
          f"MILP: {res['total_eff_contacts']:,.0f}  gap LP-MILP: "
          f"{(1 - res['total_eff_contacts'] / lp['total_eff_contacts']) * 100:.4f}%")
    assert res["total_eff_contacts"] <= lp["total_eff_contacts"] + 1e-6
    assert res["total_eff_contacts"] >= 0.5 * lp["total_eff_contacts"]


def test_real_dataset_with_share_cap_and_segment() -> None:
    v = _real()
    res = solve_budget(v["df_clean"], v["segment_cols"], v["net_media_budget"], seg_mins={"seg_18_24": 0.25},
                       max_channel_share=0.40)
    print(f"  mode={res['mode']} contacts={res['total_eff_contacts']:,.0f} "
          f"seg_18_24 share={res['segment_shares']['seg_18_24']:.4f} viol={res['max_constraint_violation']:.2e}")
    print(res["channel_summary"][["channel", "spend_kzt", "share_of_budget_pct"]].round(1).to_string(index=False))
    assert res["ok"] and res["mode"] == "milp"
    assert res["segment_shares"]["seg_18_24"] >= 0.25 - 1e-9
    assert (res["channel_summary"]["spend_kzt"] <= 0.40 * 1_500_000 + 1e-6).all()
    assert res["max_constraint_violation"] < 1e-6
    n_in_plan = int(res["channel_summary"]["in_plan"].sum())
    assert n_in_plan >= 3


# --------------------------------------------------------------------------------------
# 6. Analytics
# --------------------------------------------------------------------------------------

def test_budget_curve_lp_is_concave_with_rising_marginal_cpm() -> None:
    df = make_df([
        {"channel_id": "A", "tier": 1, "cap": 400_000, "slope": 5},
        {"channel_id": "A", "tier": 2, "cap": 400_000, "slope": 3},
        {"channel_id": "B", "tier": 1, "cap": 400_000, "slope": 4},
        {"channel_id": "B", "tier": 2, "cap": 400_000, "slope": 2},
    ])
    curve = build_budget_curve(df, [], 100_000, 1_400_000, n_points=14)
    print(curve[["budget_kzt", "total_eff_contacts", "marginal_eff_cpm", "marginal_source"]].round(2).to_string(index=False))
    assert curve["ok"].all() and (curve["mode"] == "lp").all()
    c = curve["total_eff_contacts"].to_numpy()
    assert np.all(np.diff(c) >= -1e-6)
    assert np.all(np.diff(np.diff(c)) <= 1e-6)                       # diminishing returns
    m = curve["marginal_eff_cpm"].dropna().to_numpy()
    assert np.all(np.diff(m) >= -1e-6)                               # marginal price never falls


def test_analytics_on_real_dataset() -> None:
    v = _real()
    df, seg, budget = v["df_clean"], v["segment_cols"], v["net_media_budget"]
    kw = {"max_channel_share": 0.40}
    opt = solve_budget(df, seg, budget, **kw)
    assert opt["ok"]

    cmp_ = compare_with_baseline(df, opt, budget)
    print(cmp_["summary"].round(2).to_string(index=False))
    for n in cmp_["notes"]:
        print("  note:", n)
    s = cmp_["summary"]
    assert len(s) == 3
    assert s.loc[0, "eff_contacts"] >= s.loc[1, "eff_contacts"] - 1e-6        # optimum beats current spend
    assert cmp_["uplift_vs_current_pct"] > 0 and cmp_["saved_vs_current_kzt"] > 0
    assert cmp_["saved_vs_equal_kzt"] >= 0

    curve = build_budget_curve(df, seg, 500_000, 3_000_000, n_points=8, **kw)
    print(curve[["budget_kzt", "mode", "total_eff_contacts", "marginal_eff_cpm", "marginal_source", "n_channels"]]
          .round(1).to_string(index=False))
    assert curve["ok"].all() and curve["marginal_eff_cpm"].notna().any()

    expl = explain_decisions(df, opt)
    print("  explanations:")
    for line in expl:
        print("   -", line)
    zero_channels = int((opt["channel_summary"]["spend_kzt"] <= 1e-9).sum())
    assert len(expl) >= zero_channels >= 1
    assert all(isinstance(e, str) and e for e in expl)

    st = stress_test_prices(df, seg, budget, **kw)
    print(st["uniform"].round(2).to_string(index=False))
    print("  " + st["notes"][0])
    assert len(st["uniform"]) == 5 and st["uniform"]["ok"].all()
    base_row = st["uniform"].loc[st["uniform"]["shock_pct"] == 0.0].iloc[0]
    assert abs(base_row["eff_contacts_reoptimized"] - opt["total_eff_contacts"]) < 1e-3
    assert len(st["core_channels"]) >= 1

    blob = export_excel_bytes(df, opt, cmp_, opt["constraints"],
                              {"Бюджет, ₸": budget, "Источник данных": "data/almaty_2026.csv"})
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(blob))
    print(f"  xlsx: {len(blob):,} bytes, sheets={wb.sheetnames}")
    assert wb.sheetnames == ["Итог по каналам", "По ступеням", "Сравнение", "Ограничения"]
    assert wb["По ступеням"].max_row == len(df) + 1


# --------------------------------------------------------------------------------------
# Plain-script runner
# --------------------------------------------------------------------------------------

def _run_all() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        print(f"\n=== {name} ===")
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            traceback.print_exc()
            print(f"FAIL {name}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
