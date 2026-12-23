"""
FPL Draft Analytics Engine (v2.6 Production Backend)
----------------------------------------------------
Unified 50/50 Ensemble (V1 Calibrated + V2.5 Component Ridge) with:
  - Permanent `code`-based Classic/Draft ID sync
  - Zero-lookahead Home/Away team xG & xGC ratings
  - Optional live bookmaker Odds API anchor for GW1 (automatic xG fallback)
  - Exact 1x discrete Poisson GKP save & GC penalty math (2026/27 rules)
  - Automated non-stat FPL API context:
      * Set-piece & penalty order badges (#1 PEN / #1 COR / #1 FK)
      * Prior-season baseline (`history_past`) blended into ROS for low-minute players
      * Classic price & ownership consensus anchor inside ROS Drop Guard
      * Official injury news + parsed expected-return-date availability ramp
  - Structured Human-in-the-Loop "Eye Test" Override Layer:
      * Non-destructive live recalculation from editable xMins (0-90) & bounded ±15% role nudge
      * Season-long CSV export/import & automatic out-of-sample override accuracy grading
  - "Glass-Box" point-by-point component breakdown & 6-GW fixture schedule per player
  - 6-GW Split Attack vs. Defense Fixture Ticker + 2-Week-Ahead Fixture Swing Stash Radar
  - Correlated Match-Level Monte Carlo simulator (Classic & H2H auto-detect)
  - 4-GW Starting-XI Waiver Simulator with ROS Drop Guard, Round-2 Snipe Radar,
    6-GW GKP & DEF Rotation Finders, and Multi-Move Chained Waiver Queue Simulator
  - 4-GW Starting-XI Trade Brute-Forcer + Custom Trade Sandbox
"""

from __future__ import annotations

import copy
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson, spearmanr
from sklearn.linear_model import RidgeCV

# =============================================================================
# CONSTANTS & 2026/27 FPL SCORING RULES
# =============================================================================
GOAL_PTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_ORDER = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
VALID_FORMATIONS = [
    (3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2),
    (4, 5, 1), (5, 2, 3), (5, 3, 2), (5, 4, 1),
]
POS_STD = {"GKP": 2.65, "DEF": 2.73, "MID": 2.94, "FWD": 3.38}

POS_PRIORS_25 = {
    "GKP": {"xg": 0.00, "xa": 0.01, "dc_hr": 0.00, "sv": 3.0, "bon": 0.25, "crd": 0.06},
    "DEF": {"xg": 0.06, "xa": 0.07, "dc_hr": 0.25, "sv": 0.0, "bon": 0.22, "crd": 0.16},
    "MID": {"xg": 0.16, "xa": 0.14, "dc_hr": 0.14, "sv": 0.0, "bon": 0.28, "crd": 0.15},
    "FWD": {"xg": 0.34, "xa": 0.11, "dc_hr": 0.02, "sv": 0.0, "bon": 0.38, "crd": 0.13},
}
RIDGE_FEATS = [
    "c_app", "c_goal", "c_ast", "c_cs", "c_gc",
    "c_sv", "c_dc", "c_bon", "c_crd", "is_home",
]
COMP_LABELS = {
    "c_app": "Appearance (60+ / Sub)",
    "c_goal": "Expected Goals (xG)",
    "c_ast": "Expected Assists (xA)",
    "c_cs": "Clean Sheet",
    "c_gc": "Goals Conceded Penalty",
    "c_sv": "Goalkeeper Saves",
    "c_dc": "Defensive Contributions",
    "c_bon": "Bonus Points",
    "c_crd": "Cards Penalty",
    "is_home": "Home Advantage",
}
DEFAULT_V1_PARAMS = [0.690, 0.123, 0.450, 0.015, 0.052, 0.918]

K_SV = np.arange(0, 22)
K_GC = np.arange(0, 15)

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

TEAM_ALIASES = {
    "arsenal": "arsenal",
    "aston villa": "aston villa",
    "afc bournemouth": "bournemouth",
    "bournemouth": "bournemouth",
    "brentford": "brentford",
    "brighton and hove albion": "brighton",
    "brighton & hove albion": "brighton",
    "brighton": "brighton",
    "burnley": "burnley",
    "chelsea": "chelsea",
    "coventry city": "coventry",
    "coventry": "coventry",
    "crystal palace": "crystal palace",
    "everton": "everton",
    "fulham": "fulham",
    "hull city": "hull",
    "hull": "hull",
    "ipswich town": "ipswich",
    "ipswich": "ipswich",
    "leeds united": "leeds",
    "leeds": "leeds",
    "leicester city": "leicester",
    "leicester": "leicester",
    "liverpool": "liverpool",
    "manchester city": "man city",
    "man city": "man city",
    "manchester united": "man utd",
    "man utd": "man utd",
    "man united": "man utd",
    "middlesbrough": "middlesbrough",
    "newcastle united": "newcastle",
    "newcastle": "newcastle",
    "nottingham forest": "nott'm forest",
    "nott'm forest": "nott'm forest",
    "nottm forest": "nott'm forest",
    "sheffield united": "sheffield utd",
    "sheffield utd": "sheffield utd",
    "southampton": "southampton",
    "sunderland": "sunderland",
    "sunderland afc": "sunderland",
    "tottenham hotspur": "spurs",
    "tottenham": "spurs",
    "spurs": "spurs",
    "west ham united": "west ham",
    "west ham": "west ham",
    "wolverhampton wanderers": "wolves",
    "wolverhampton": "wolves",
    "wolves": "wolves",
}


# =============================================================================
# EXACT DISCRETE POISSON SCORING HELPERS (APPLIED ONCE)
# =============================================================================
def scalar_save_pts(lam: float) -> float:
    lam = float(max(0.0, lam))
    if lam == 0.0:
        return 0.0
    return float(np.sum(poisson.pmf(K_SV, lam) * (K_SV // 3)))


def scalar_gc_pen(lam: float) -> float:
    lam = float(max(0.0, lam))
    if lam == 0.0:
        return 0.0
    return -float(np.sum(poisson.pmf(K_GC, lam) * (K_GC // 2)))


def match_xpts_exact(m: Dict[str, Any], pos: str) -> float:
    """Single-match underlying xPts under 2026/27 rules with exact Poisson GKP saves & GC."""
    mins = int(m.get("minutes", 0) or 0)
    if mins == 0:
        return 0.0
    app = 2.0 if mins >= 60 else 1.0
    xg = float(m.get("expected_goals", 0) or 0)
    xa = float(m.get("expected_assists", 0) or 0)
    xgc = float(m.get("expected_goals_conceded", 0) or 0)
    dc = float(m.get("defensive_contribution", 0) or 0)
    sv = float(m.get("saves", 0) or 0)
    bon = float(m.get("bonus", 0) or 0)
    crd = int(m.get("yellow_cards", 0) or 0) + 3 * int(m.get("red_cards", 0) or 0)
    cs = (float(np.exp(-xgc)) * CS_PTS[pos]) if mins >= 60 else 0.0
    gc = scalar_gc_pen(xgc) if (mins >= 60 and pos in ("GKP", "DEF")) else 0.0
    dcp = (2.0 * float(poisson.sf(9 if pos == "DEF" else 11, dc))) if (mins >= 45 and pos != "GKP") else 0.0
    svp = scalar_save_pts(sv) if pos == "GKP" else 0.0
    return app + xg * GOAL_PTS[pos] + xa * 3.0 + cs + gc + dcp + svp + bon - crd


def shrunk_rate_25(
    tot_stat: float,
    tot_mins: float,
    rec_stat: float,
    rec_mins: float,
    prior_per90: float,
    prior_mins: float = 180.0,
) -> float:
    """Light Bayesian shrinkage preserving role changes & star separation (35% season / 65% recent)."""
    s_rate = (tot_stat + prior_per90 * (prior_mins / 90.0)) / ((tot_mins + prior_mins) / 90.0)
    r_rate = (rec_stat + s_rate * (180.0 / 90.0)) / ((rec_mins + 180.0) / 90.0)
    return 0.35 * s_rate + 0.65 * r_rate


# =============================================================================
# AUTOMATED NON-STAT CONTEXT HELPERS (SET PIECES, INJURY RAMP, PRIOR SEASON)
# =============================================================================
def build_set_piece_badge(row: pd.Series) -> str:
    """Extract #1 set-piece duties already provided by FPL bootstrap-static."""
    badges = []
    pen_o = pd.to_numeric(row.get("penalties_order", np.nan), errors="coerce")
    cor_o = pd.to_numeric(row.get("corners_and_indirect_freekicks_order", np.nan), errors="coerce")
    fk_o = pd.to_numeric(row.get("direct_freekicks_order", np.nan), errors="coerce")
    if pd.notna(pen_o) and int(pen_o) == 1:
        badges.append("PEN#1")
    elif pd.notna(pen_o) and int(pen_o) == 2:
        badges.append("PEN#2")
    if pd.notna(cor_o) and int(cor_o) == 1:
        badges.append("COR#1")
    if pd.notna(fk_o) and int(fk_o) == 1:
        badges.append("FK#1")
    return " · ".join(badges)


def parse_expected_return_date(news_text: str, ref_dt: datetime) -> Optional[datetime]:
    """Parse FPL official injury return dates like 'Expected back 02 Jan' or 'Expected back 14 Feb'."""
    if not news_text or not isinstance(news_text, str):
        return None
    m = re.search(r"expected back\s+(\d{1,2})\s+([A-Za-z]{3})", news_text, flags=re.IGNORECASE)
    if not m:
        return None
    day = int(m.group(1))
    mon_str = m.group(2).lower()[:3]
    month = MONTH_MAP.get(mon_str)
    if not month:
        return None
    year = ref_dt.year
    if month < ref_dt.month - 2:
        year += 1
    elif month > ref_dt.month + 8:
        year -= 1
    try:
        return datetime(year, month, day, tzinfo=timezone.utc)
    except ValueError:
        return None


def compute_availability_ramp(
    status: str,
    play_prob: float,
    news_text: str,
    gw_dates: List[Optional[datetime]],
    ref_dt: datetime,
) -> Tuple[List[float], str]:
    """
    Build a 6-week availability multiplier vector [a_gw1 .. a_gw6] using official FPL news.
    - Available ('a'): [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    - Doubtful ('d'): [play_prob, 0.90, 1.0, 1.0, 1.0, 1.0] unless return date pushes later
    - Suspended ('s'): [play_prob, 1.0, 1.0, 1.0, 1.0, 1.0] (or return date if multi-game ban)
    - Injured ('i'): if 'Expected back DD Mon' is parsed, ramps to 0.70 on return GW and 0.95 after
    """
    ret_dt = parse_expected_return_date(news_text, ref_dt)
    if status == "a":
        return [1.0] * 6, "Available"

    if status == "u":
        return [0.0] * 6, "Unavailable"

    if ret_dt is not None and any(d is not None for d in gw_dates):
        ramp = []
        returned_seen = False
        for idx, g_dt in enumerate(gw_dates):
            if idx == 0:
                ramp.append(float(play_prob))
                if g_dt is not None and g_dt >= ret_dt:
                    returned_seen = True
                continue
            if g_dt is None:
                ramp.append(0.90 if returned_seen else float(play_prob))
            elif g_dt < ret_dt:
                ramp.append(0.10 if status == "d" else 0.0)
            else:
                if not returned_seen:
                    ramp.append(0.70 if status == "i" else 0.90)
                    returned_seen = True
                else:
                    ramp.append(0.95 if status == "i" else 1.0)
        return ramp, f"Ret ~{ret_dt.strftime('%d %b')}"

    if status == "d":
        return [float(play_prob), 0.90, 1.0, 1.0, 1.0, 1.0], f"Doubtful ({int(play_prob * 100)}%)"
    if status == "s":
        return [float(play_prob), 1.0, 1.0, 1.0, 1.0, 1.0], "Suspended"
    return [float(play_prob)] * 6, "Injured (TBD)"


def extract_prior_season_ppg90(hist_past: List[Dict[str, Any]]) -> Tuple[float, int]:
    """Return (prior_season_pts_per_90, prior_minutes) from the most recent prior EPL season."""
    if not hist_past:
        return 0.0, 0
    for entry in reversed(hist_past):
        mins = int(entry.get("minutes", 0) or 0)
        pts = float(entry.get("total_points", 0) or 0)
        if mins >= 450:
            return float(pts / (mins / 90.0)), mins
    return 0.0, 0


def xmins_to_play_profile(target_xmins: float) -> Tuple[float, float, float, float, float]:
    """
    Convert an expected-minutes target (0..90) into coherent (p_60, p_sub, avg_m60, xmins_90, play_prob).
    Used by the Human-in-the-Loop Eye-Test Override layer so editing xMins updates all scoring buckets.
    """
    xm = float(np.clip(target_xmins, 0.0, 90.0))
    if xm <= 0.5:
        return 0.0, 0.0, 80.0, 0.0, 0.0
    if xm >= 60.0:
        frac = (xm - 60.0) / 30.0
        p_60 = float(np.clip(0.62 + 0.36 * frac, 0.62, 0.98))
        p_sub = float(np.clip(0.30 * (1.0 - frac), 0.01, 0.30))
        if p_60 + p_sub > 0.99:
            p_sub = 0.99 - p_60
        avg_msub = 22.0
        avg_m60 = float(np.clip((xm - p_sub * avg_msub) / max(0.50, p_60), 65.0, 90.0))
        play_prob = float(np.clip(p_60 + p_sub, 0.0, 1.0))
        return p_60, p_sub, avg_m60, xm / 90.0, play_prob
    frac = xm / 60.0
    p_60 = float(np.clip(0.60 * (frac ** 1.45), 0.0, 0.60))
    p_sub = float(np.clip(min(0.95, xm / 26.0) - p_60, 0.05, 0.85))
    if p_60 + p_sub > 0.98:
        p_sub = 0.98 - p_60
    avg_m60 = 70.0
    play_prob = float(np.clip(p_60 + p_sub, 0.0, 1.0))
    return p_60, p_sub, avg_m60, xm / 90.0, play_prob


# =============================================================================
# LIVE BOOKMAKER ODDS API ANCHOR (THE ODDS API — OPTIONAL)
# =============================================================================
def _norm_team_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s']", " ", str(name).lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return TEAM_ALIASES.get(cleaned, cleaned)


def solve_market_lambdas(
    p_home: float, p_draw: float, p_away: float, p_over25: Optional[float]
) -> Tuple[float, float]:
    """Invert vig-free 1X2 (+ Over/Under 2.5) odds into implied Poisson goals (lam_H, lam_A)."""
    ks = np.arange(0, 10)
    h_grid, a_grid = np.meshgrid(ks, ks, indexing="ij")
    mask_h = h_grid > a_grid
    mask_d = h_grid == a_grid
    mask_a = h_grid < a_grid
    mask_o25 = (h_grid + a_grid) >= 3

    def obj(x: np.ndarray) -> float:
        lh, la = x
        joint = np.outer(poisson.pmf(ks, lh), poisson.pmf(ks, la))
        loss = (
            (joint[mask_h].sum() - p_home) ** 2
            + (joint[mask_d].sum() - p_draw) ** 2
            + (joint[mask_a].sum() - p_away) ** 2
        )
        if p_over25 is not None:
            loss += 1.5 * ((joint[mask_o25].sum() - p_over25) ** 2)
        else:
            loss += 0.08 * ((lh + la - 2.65) ** 2)
        return float(loss)

    res = minimize(obj, x0=[1.45, 1.15], bounds=[(0.25, 4.20), (0.25, 4.20)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def fetch_odds_api_gw1(
    odds_api_key: Optional[str],
    teams_df: pd.DataFrame,
    upcoming_df: pd.DataFrame,
    next_gw: int,
    session: requests.Session,
) -> Tuple[Dict[Tuple[int, int], Tuple[float, float]], pd.DataFrame, str]:
    """Pull live EPL 1X2 + Totals odds from The Odds API."""
    if not odds_api_key or not str(odds_api_key).strip():
        return {}, pd.DataFrame(), "Off (using zero-lookahead xG/xGC ratings)"

    url = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds/"
    params = {
        "apiKey": str(odds_api_key).strip(),
        "regions": "uk,eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
    }
    try:
        resp = session.get(url, params=params, timeout=12)
        if resp.status_code != 200:
            return {}, pd.DataFrame(), f"Odds API error ({resp.status_code}) — fell back to xG ratings"
        events = resp.json()
        rem_credits = resp.headers.get("x-requests-remaining", "?")
    except Exception as exc:
        return {}, pd.DataFrame(), f"Odds API unreachable ({type(exc).__name__}) — fell back to xG ratings"

    name_to_id: Dict[str, int] = {}
    id_to_short: Dict[int, str] = {}
    for _, t in teams_df.iterrows():
        tid = int(t["id"])
        id_to_short[tid] = str(t["short_name"])
        for raw in (t.get("name", ""), t.get("short_name", "")):
            name_to_id[_norm_team_name(raw)] = tid

    def resolve_tid(raw_name: str) -> Optional[int]:
        norm = _norm_team_name(raw_name)
        if norm in name_to_id:
            return name_to_id[norm]
        tokens = set(norm.split())
        best_id, best_overlap = None, 0
        for cand_name, tid in name_to_id.items():
            ov = len(tokens & set(cand_name.split()))
            if ov > best_overlap:
                best_overlap, best_id = ov, tid
        return best_id if best_overlap >= 1 else None

    gw1_fix = upcoming_df[upcoming_df["event"] == next_gw]
    gw1_pairs = {(int(r["team_h"]), int(r["team_a"])) for _, r in gw1_fix.iterrows()}

    market_lambdas: Dict[Tuple[int, int], Tuple[float, float]] = {}
    rows = []

    for ev in events:
        h_name, a_name = ev.get("home_team", ""), ev.get("away_team", "")
        hid, aid = resolve_tid(h_name), resolve_tid(a_name)
        if hid is None or aid is None or (hid, aid) not in gw1_pairs:
            continue

        p_h_list, p_d_list, p_a_list, p_o25_list = [], [], [], []
        for bm in ev.get("bookmakers", []):
            for mkt in bm.get("markets", []):
                key = mkt.get("key")
                outcomes = mkt.get("outcomes", [])
                if key == "h2h" and len(outcomes) == 3:
                    omap = {o.get("name"): float(o.get("price", 0) or 0) for o in outcomes}
                    oh, oa, od = omap.get(h_name, 0), omap.get(a_name, 0), omap.get("Draw", 0)
                    if oh > 1.0 and oa > 1.0 and od > 1.0:
                        inv = np.array([1.0 / oh, 1.0 / od, 1.0 / oa])
                        inv /= inv.sum()
                        p_h_list.append(inv[0])
                        p_d_list.append(inv[1])
                        p_a_list.append(inv[2])
                elif key == "totals":
                    over25 = [float(o["price"]) for o in outcomes if o.get("name") == "Over" and float(o.get("point", 0) or 0) == 2.5]
                    under25 = [float(o["price"]) for o in outcomes if o.get("name") == "Under" and float(o.get("point", 0) or 0) == 2.5]
                    if over25 and under25 and over25[0] > 1.0 and under25[0] > 1.0:
                        inv = np.array([1.0 / over25[0], 1.0 / under25[0]])
                        inv /= inv.sum()
                        p_o25_list.append(inv[0])

        if p_h_list:
            ph, pd_, pa = float(np.mean(p_h_list)), float(np.mean(p_d_list)), float(np.mean(p_a_list))
            po25 = float(np.mean(p_o25_list)) if p_o25_list else None
            lh, la = solve_market_lambdas(ph, pd_, pa, po25)
            market_lambdas[(hid, aid)] = (lh, la)
            rows.append({
                "Fixture": f"{id_to_short[hid]} vs {id_to_short[aid]}",
                "Home_xG_Mkt": lh,
                "Away_xG_Mkt": la,
                "Home_CS%": float(np.exp(-la) * 100.0),
                "Away_CS%": float(np.exp(-lh) * 100.0),
                "Home_Win%": ph * 100.0,
                "Draw%": pd_ * 100.0,
                "Away_Win%": pa * 100.0,
                "Books": len(p_h_list),
            })

    if not market_lambdas:
        return {}, pd.DataFrame(), f"No GW {next_gw} matches found in Odds API yet (credits left: {rem_credits})"

    status = f"Active ({len(market_lambdas)}/{len(gw1_pairs)} GW {next_gw} matches anchored | credits left: {rem_credits})"
    return market_lambdas, pd.DataFrame(rows), status


# =============================================================================
# ZERO-LOOKAHEAD TEAM xG & xGC RATINGS
# =============================================================================
def build_team_match_xg_table(
    hist_cache: Dict[int, List[Dict[str, Any]]],
    pid_to_team: Dict[int, int],
    fixtures_df: pd.DataFrame,
) -> pd.DataFrame:
    tm_agg: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for pid, hist in hist_cache.items():
        tid = pid_to_team.get(pid)
        if tid is None:
            continue
        for m in hist:
            fid = int(m.get("fixture", 0) or 0)
            gw = int(m.get("round", 0) or 0)
            wh = bool(m.get("was_home", False))
            mins = int(m.get("minutes", 0) or 0)
            xg = float(m.get("expected_goals", 0) or 0)
            xgc = float(m.get("expected_goals_conceded", 0) or 0)
            gf = float((m.get("team_h_score") if wh else m.get("team_a_score")) or 0)
            ga = float((m.get("team_a_score") if wh else m.get("team_h_score")) or 0)
            key = (fid, tid)
            if key not in tm_agg:
                tm_agg[key] = {
                    "gw": gw, "team": tid, "was_home": wh,
                    "xg": 0.0, "xgc_90": 0.0, "xgc_any": 0.0, "gf": gf, "ga": ga,
                }
            tm_agg[key]["xg"] += xg
            tm_agg[key]["xgc_any"] = max(tm_agg[key]["xgc_any"], xgc)
            if mins >= 80:
                tm_agg[key]["xgc_90"] = max(tm_agg[key]["xgc_90"], xgc)

    if tm_agg:
        tm_df = pd.DataFrame(tm_agg.values())
        tm_df["xgc"] = np.where(tm_df["xgc_90"] > 0, tm_df["xgc_90"], tm_df["xgc_any"])
        tm_df["att_raw"] = 0.75 * tm_df["xg"] + 0.25 * tm_df["gf"]
        tm_df["def_raw"] = 0.75 * tm_df["xgc"] + 0.25 * tm_df["ga"]
        return tm_df

    fin = fixtures_df[fixtures_df["finished"] == True].copy()
    rows = []
    for _, r in fin.iterrows():
        gw = int(r.get("event", 0) or 0)
        th, ta = int(r["team_h"]), int(r["team_a"])
        gh = float(r.get("team_h_score", 0) or 0)
        ga = float(r.get("team_a_score", 0) or 0)
        rows.append({"gw": gw, "team": th, "was_home": True, "att_raw": gh, "def_raw": ga})
        rows.append({"gw": gw, "team": ta, "was_home": False, "att_raw": ga, "def_raw": gh})
    return pd.DataFrame(rows)


def compute_xg_ratings_before_gw(
    tm_df: pd.DataFrame, team_ids: List[int], max_gw_exclusive: int, prior: float = 6.0
) -> Tuple[Dict[int, Dict[str, float]], float, float]:
    sub = tm_df[tm_df["gw"] < max_gw_exclusive] if not tm_df.empty else pd.DataFrame()
    if sub.empty:
        return (
            {int(tid): {"att_h": 1.0, "att_a": 1.0, "def_h": 1.0, "def_a": 1.0} for tid in team_ids},
            1.45,
            1.15,
        )
    h_sub = sub[sub["was_home"] == True]
    a_sub = sub[sub["was_home"] == False]
    lg_h_xg = float(h_sub["att_raw"].mean()) if len(h_sub) else 1.45
    lg_a_xg = float(a_sub["att_raw"].mean()) if len(a_sub) else 1.15
    lg_h_ga = float(h_sub["def_raw"].mean()) if len(h_sub) else 1.15
    lg_a_ga = float(a_sub["def_raw"].mean()) if len(a_sub) else 1.45

    ratings: Dict[int, Dict[str, float]] = {}
    for tid in team_ids:
        hg = h_sub[h_sub["team"] == tid]
        ag = a_sub[a_sub["team"] == tid]
        att_h = (hg["att_raw"].sum() + prior * lg_h_xg) / (len(hg) + prior)
        att_a = (ag["att_raw"].sum() + prior * lg_a_xg) / (len(ag) + prior)
        def_h = (hg["def_raw"].sum() + prior * lg_h_ga) / (len(hg) + prior)
        def_a = (ag["def_raw"].sum() + prior * lg_a_ga) / (len(ag) + prior)
        ratings[int(tid)] = {
            "att_h": float(att_h / lg_h_xg),
            "att_a": float(att_a / lg_a_xg),
            "def_h": float(def_h / lg_h_ga),
            "def_a": float(def_a / lg_a_ga),
        }
    return ratings, lg_h_xg, lg_a_xg


# =============================================================================
# UNIFIED V1 + V2.5 FEATURE BUILDER & WALK-FORWARD BACKTEST
# =============================================================================
def _fixture_factors(
    tid: int,
    opp_id: int,
    was_home: bool,
    ratings: Dict[int, Dict[str, float]],
    lg_h: float,
    lg_a: float,
    market_pair: Optional[Tuple[float, float]] = None,
    market_weight: float = 0.75,
) -> Tuple[float, float, float, float, float, float]:
    t_rat = ratings.get(tid, {"att_h": 1.0, "att_a": 1.0, "def_h": 1.0, "def_a": 1.0})
    o_rat = ratings.get(opp_id, {"att_h": 1.0, "att_a": 1.0, "def_h": 1.0, "def_a": 1.0})
    lg_avg = (lg_h + lg_a) / 2.0

    if was_home:
        opp_def_weak = float(np.clip(o_rat["def_a"], 0.60, 1.60))
        opp_att_str = float(np.clip(o_rat["att_a"], 0.60, 1.60))
        team_att_str = float(np.clip(t_rat["att_h"], 0.60, 1.60))
        team_def_weak = float(np.clip(t_rat["def_h"], 0.60, 1.60))
        venue_att_mult = lg_h / lg_avg
        lam_gf_xg = lg_h * (team_att_str ** 0.75) * (opp_def_weak ** 0.75)
        lam_gc_xg = lg_a * (team_def_weak ** 0.75) * (opp_att_str ** 0.75)
    else:
        opp_def_weak = float(np.clip(o_rat["def_h"], 0.60, 1.60))
        opp_att_str = float(np.clip(o_rat["att_h"], 0.60, 1.60))
        team_att_str = float(np.clip(t_rat["att_a"], 0.60, 1.60))
        team_def_weak = float(np.clip(t_rat["def_a"], 0.60, 1.60))
        venue_att_mult = lg_a / lg_avg
        lam_gf_xg = lg_a * (team_att_str ** 0.75) * (opp_def_weak ** 0.75)
        lam_gc_xg = lg_h * (team_def_weak ** 0.75) * (opp_att_str ** 0.75)

    att_mult_xg = float(np.clip(opp_def_weak * venue_att_mult, 0.55, 1.65))
    def_mult_xg = float(np.clip(opp_att_str, 0.60, 1.60))

    if market_pair is not None and market_weight > 0.0:
        mkt_h, mkt_a = market_pair
        mkt_gf = mkt_h if was_home else mkt_a
        mkt_gc = mkt_a if was_home else mkt_h
        lam_gf = (1.0 - market_weight) * lam_gf_xg + market_weight * mkt_gf
        lam_gc = (1.0 - market_weight) * lam_gc_xg + market_weight * mkt_gc
        gf_ratio = float(np.clip(lam_gf / max(0.35, lam_gf_xg), 0.70, 1.40))
        gc_ratio = float(np.clip(lam_gc / max(0.35, lam_gc_xg), 0.70, 1.40))
        att_mult = float(np.clip(att_mult_xg * gf_ratio, 0.55, 1.75))
        def_mult = float(np.clip(def_mult_xg * gc_ratio, 0.55, 1.75))
        opp_def_weak = float(np.clip(opp_def_weak * gf_ratio, 0.55, 1.75))
        opp_att_str = float(np.clip(opp_att_str * gc_ratio, 0.55, 1.75))
    else:
        lam_gf, lam_gc = lam_gf_xg, lam_gc_xg
        att_mult, def_mult = att_mult_xg, def_mult_xg

    return att_mult, def_mult, lam_gf, lam_gc, opp_def_weak, opp_att_str


def _v1_fix_edge(pos: str, opp_def_weak: float, opp_att_str: float) -> float:
    att_e = opp_def_weak - 1.0
    def_e = (1.0 / max(0.4, opp_att_str)) - 1.0
    if pos == "GKP":
        return def_e
    if pos == "DEF":
        return 0.75 * def_e + 0.25 * att_e
    if pos == "MID":
        return 0.85 * att_e + 0.15 * def_e
    return att_e


def _compute_player_state_from_hist(hist: List[Dict[str, Any]], pos: str) -> Dict[str, float]:
    pr = POS_PRIORS_25[pos]
    dc_thresh = 10 if pos == "DEF" else 12
    n = len(hist)
    if n == 0:
        return {
            "n_matches": 0, "tot_mins": 0.0, "r5_mins": 0.0,
            "p_60": 0.0, "p_sub": 0.0, "avg_m60": 85.0, "avg_msub": 22.0, "xmins_90": 0.0,
            "xg90": pr["xg"], "xa90": pr["xa"], "sv90": pr["sv"],
            "bon90": pr["bon"], "crd90": pr["crd"], "dc_hr": pr["dc_hr"],
            "s_xpts": 0.0, "r5_xpts": 0.0, "ppg": 0.0, "frm": 0.0,
        }

    mins_arr = np.array([int(m.get("minutes", 0) or 0) for m in hist], dtype=float)
    pts_arr = np.array([float(m.get("total_points", 0) or 0) for m in hist], dtype=float)
    xg_arr = np.array([float(m.get("expected_goals", 0) or 0) for m in hist], dtype=float)
    xa_arr = np.array([float(m.get("expected_assists", 0) or 0) for m in hist], dtype=float)
    dc_arr = np.array([float(m.get("defensive_contribution", 0) or 0) for m in hist], dtype=float)
    sv_arr = np.array([float(m.get("saves", 0) or 0) for m in hist], dtype=float)
    bon_arr = np.array([float(m.get("bonus", 0) or 0) for m in hist], dtype=float)
    crd_arr = np.array(
        [int(m.get("yellow_cards", 0) or 0) + 3 * int(m.get("red_cards", 0) or 0) for m in hist],
        dtype=float,
    )
    v1_x_arr = np.array([match_xpts_exact(m, pos) for m in hist], dtype=float)

    rec_m = mins_arr[max(0, n - 8):]
    dec_w = 0.78 ** np.arange(len(rec_m) - 1, -1, -1)
    dec_w /= dec_w.sum()

    p_60 = 0.97 * (0.70 * float(np.sum(dec_w * (rec_m >= 60))) + 0.30 * float(np.mean(mins_arr >= 60)))
    p_sub = 0.97 * (
        0.70 * float(np.sum(dec_w * ((rec_m > 0) & (rec_m < 60))))
        + 0.30 * float(np.mean((mins_arr > 0) & (mins_arr < 60)))
    )
    m60_v = mins_arr[mins_arr >= 60]
    msub_v = mins_arr[(mins_arr > 0) & (mins_arr < 60)]
    avg_m60 = float(np.mean(m60_v)) if len(m60_v) else 85.0
    avg_msub = float(np.mean(msub_v)) if len(msub_v) else 22.0
    xmins_90 = (p_60 * avg_m60 + p_sub * avg_msub) / 90.0

    tot_m = float(mins_arr.sum())
    r5_s = max(0, n - 5)
    r5_m = float(mins_arr[r5_s:].sum())

    xg90 = shrunk_rate_25(xg_arr.sum(), tot_m, xg_arr[r5_s:].sum(), r5_m, pr["xg"], 180.0)
    xa90 = shrunk_rate_25(xa_arr.sum(), tot_m, xa_arr[r5_s:].sum(), r5_m, pr["xa"], 180.0)
    sv90 = shrunk_rate_25(sv_arr.sum(), tot_m, sv_arr[r5_s:].sum(), r5_m, pr["sv"], 180.0)
    bon90 = shrunk_rate_25(bon_arr.sum(), tot_m, bon_arr[r5_s:].sum(), r5_m, pr["bon"], 270.0)
    crd90 = shrunk_rate_25(crd_arr.sum(), tot_m, crd_arr[r5_s:].sum(), r5_m, pr["crd"], 270.0)

    starts_mask = mins_arr >= 60
    n_starts = float(starts_mask.sum())
    dc_hits_tot = float(((dc_arr >= dc_thresh).astype(float))[starts_mask].sum()) if pos != "GKP" else 0.0
    dc_hr = (dc_hits_tot + 4.0 * pr["dc_hr"]) / (n_starts + 4.0) if pos != "GKP" else 0.0

    return {
        "n_matches": n,
        "tot_mins": tot_m,
        "r5_mins": r5_m,
        "p_60": p_60,
        "p_sub": p_sub,
        "avg_m60": avg_m60,
        "avg_msub": avg_msub,
        "xmins_90": xmins_90,
        "xg90": xg90,
        "xa90": xa90,
        "sv90": sv90,
        "bon90": bon90,
        "crd90": crd90,
        "dc_hr": dc_hr,
        "s_xpts": float(np.mean(v1_x_arr)),
        "r5_xpts": float(np.mean(v1_x_arr[r5_s:])),
        "ppg": float(np.mean(pts_arr)),
        "frm": float(np.mean(pts_arr[r5_s:])),
    }


def _match_components(
    st: Dict[str, float],
    pos: str,
    was_home: bool,
    att_mult: float,
    def_mult: float,
    lam_gc: float,
) -> Dict[str, float]:
    p_60 = st["p_60"]
    p_sub = st["p_sub"]
    avg_m60 = st["avg_m60"]
    xmins_90 = st["xmins_90"]

    c_app = 2.0 * p_60 + 1.0 * p_sub
    c_goal = xmins_90 * st["xg90"] * (att_mult ** 0.85) * GOAL_PTS[pos]
    c_ast = xmins_90 * st["xa90"] * (att_mult ** 0.85) * 3.0
    c_cs = p_60 * float(np.exp(-lam_gc * (avg_m60 / 90.0))) * CS_PTS[pos]
    c_gc = p_60 * scalar_gc_pen(lam_gc * (avg_m60 / 90.0)) if pos in ("GKP", "DEF") else 0.0
    c_sv = p_60 * scalar_save_pts(st["sv90"] * (avg_m60 / 90.0) * (def_mult ** 0.55)) if pos == "GKP" else 0.0
    c_dc = p_60 * 2.0 * float(np.clip(st["dc_hr"] * (def_mult ** 0.25), 0.0, 0.95)) if pos != "GKP" else 0.0
    c_bon = xmins_90 * st["bon90"] * (0.5 + 0.5 * (att_mult if pos in ("MID", "FWD") else (1.0 / def_mult)))
    c_crd = -xmins_90 * st["crd90"]

    return {
        "c_app": c_app, "c_goal": c_goal, "c_ast": c_ast,
        "c_cs": c_cs, "c_gc": c_gc, "c_sv": c_sv,
        "c_dc": c_dc, "c_bon": c_bon, "c_crd": c_crd,
        "is_home": float(int(was_home)),
    }


def _predict_single_fixture_detailed(
    st: Dict[str, float],
    pos: str,
    fix: Dict[str, Any],
    v1_params: List[float],
    ridge_model: Any,
    xmins_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Returns full Glass-Box breakdown for a single fixture:
      - p_v1, p_r25, p_ens (50/50 ensemble), comp (raw physical components)
    If `xmins_override` is supplied (0..90), cleanly updates both V2.5 components and V1 minutes scaling.
    """
    b0, ws, wr, wp, wf, kf = v1_params
    use_st = st
    v1_min_ratio = 1.0
    v1_app_delta = 0.0

    if xmins_override is not None:
        p60_o, psub_o, m60_o, xm90_o, _ = xmins_to_play_profile(xmins_override)
        use_st = dict(st)
        old_xm90 = max(0.15, st["xmins_90"])
        old_app = 2.0 * st["p_60"] + 1.0 * st["p_sub"]
        new_app = 2.0 * p60_o + 1.0 * psub_o
        v1_min_ratio = float(np.clip(xm90_o / old_xm90, 0.0, 1.50))
        v1_app_delta = new_app - old_app
        use_st["p_60"] = p60_o
        use_st["p_sub"] = psub_o
        use_st["avg_m60"] = m60_o
        use_st["xmins_90"] = xm90_o

    r5_eff = use_st["r5_xpts"] if use_st["r5_mins"] >= 90 else use_st["s_xpts"]
    v1_fe = _v1_fix_edge(pos, fix["opp_def_weak"], fix["opp_att_str"])
    v1_base = b0 + ws * use_st["s_xpts"] + wr * r5_eff + wp * use_st["ppg"] + wf * use_st["frm"]
    if xmins_override is not None:
        if xmins_override <= 0.5:
            p_v1 = 0.0
        else:
            p_v1 = max(0.0, (v1_base * v1_min_ratio + 0.35 * v1_app_delta) * float(np.clip(1.0 + kf * v1_fe, 0.65, 1.35)))
    else:
        p_v1 = max(0.0, v1_base * float(np.clip(1.0 + kf * v1_fe, 0.65, 1.35)))

    comp = _match_components(
        use_st, pos, fix["was_home"], fix["att_mult"], fix["def_mult"], fix["lam_gc"]
    )
    if xmins_override is not None and xmins_override <= 0.5:
        p_r25 = 0.0
    elif ridge_model is not None:
        x_vec = np.array([comp[f] for f in RIDGE_FEATS], dtype=float)
        p_r25 = max(0.0, float(ridge_model.intercept_ + np.dot(ridge_model.coef_, x_vec)))
    else:
        p_r25 = max(0.0, sum(comp[f] for f in RIDGE_FEATS if f != "is_home"))

    p_ens = 0.50 * p_v1 + 0.50 * p_r25
    return {"p_v1": p_v1, "p_r25": p_r25, "p_ens": p_ens, "comp": comp}


def _v1_predict_vec(df_rows: pd.DataFrame, p: List[float]) -> np.ndarray:
    b0, ws, wr, wp, wf, kf = p
    base = (
        b0
        + ws * df_rows["s_xpts"].values
        + wr * df_rows["r5_xpts"].values
        + wp * df_rows["ppg"].values
        + wf * df_rows["frm"].values
    )
    return np.maximum(0.0, base * np.clip(1.0 + kf * df_rows["v1_fix_e"].values, 0.65, 1.35))


def fit_and_backtest_ensemble(
    hist_cache: Dict[int, List[Dict[str, Any]]],
    pid_to_team: Dict[int, int],
    pid_to_pos: Dict[int, str],
    tm_df: pd.DataFrame,
    team_ids: List[int],
) -> Dict[str, Any]:
    all_gws = sorted(tm_df["gw"].unique().tolist()) if not tm_df.empty else []
    ratings_by_gw = {gw: compute_xg_ratings_before_gw(tm_df, team_ids, gw) for gw in all_gws}
    live_ratings, live_lg_h, live_lg_a = compute_xg_ratings_before_gw(
        tm_df, team_ids, (max(all_gws) + 1) if all_gws else 1
    )

    rows = []
    for pid, hist in hist_cache.items():
        if len(hist) < 6:
            continue
        pos = pid_to_pos.get(pid)
        tid = pid_to_team.get(pid)
        if not pos or not tid:
            continue

        mins_arr = np.array([int(m.get("minutes", 0) or 0) for m in hist], dtype=float)
        pts_arr = np.array([float(m.get("total_points", 0) or 0) for m in hist], dtype=float)
        xg_arr = np.array([float(m.get("expected_goals", 0) or 0) for m in hist], dtype=float)
        xa_arr = np.array([float(m.get("expected_assists", 0) or 0) for m in hist], dtype=float)
        dc_arr = np.array([float(m.get("defensive_contribution", 0) or 0) for m in hist], dtype=float)
        sv_arr = np.array([float(m.get("saves", 0) or 0) for m in hist], dtype=float)
        bon_arr = np.array([float(m.get("bonus", 0) or 0) for m in hist], dtype=float)
        crd_arr = np.array(
            [int(m.get("yellow_cards", 0) or 0) + 3 * int(m.get("red_cards", 0) or 0) for m in hist],
            dtype=float,
        )
        v1_x_arr = np.array([match_xpts_exact(m, pos) for m in hist], dtype=float)
        pr = POS_PRIORS_25[pos]
        dc_thresh = 10 if pos == "DEF" else 12
        dc_hit = (dc_arr >= dc_thresh).astype(float) if pos != "GKP" else np.zeros(len(hist))

        for i in range(5, len(hist)):
            if mins_arr[i - 5:i].sum() < 180:
                continue
            gw = int(hist[i].get("round", 0) or 0)
            opp_id = int(hist[i].get("opponent_team", 0) or 0)
            was_home = bool(hist[i].get("was_home", False))
            ratings, lg_h, lg_a = ratings_by_gw.get(gw, (live_ratings, live_lg_h, live_lg_a))

            att_mult, def_mult, _, lam_gc, opp_def_weak, opp_att_str = _fixture_factors(
                tid, opp_id, was_home, ratings, lg_h, lg_a
            )

            w_start = max(0, i - 8)
            rec_m = mins_arr[w_start:i]
            dec_w = 0.78 ** np.arange(len(rec_m) - 1, -1, -1)
            dec_w /= dec_w.sum()

            p_60 = 0.97 * (0.70 * float(np.sum(dec_w * (rec_m >= 60))) + 0.30 * float(np.mean(mins_arr[:i] >= 60)))
            p_sub = 0.97 * (
                0.70 * float(np.sum(dec_w * ((rec_m > 0) & (rec_m < 60))))
                + 0.30 * float(np.mean((mins_arr[:i] > 0) & (mins_arr[:i] < 60)))
            )
            m60_v = mins_arr[:i][mins_arr[:i] >= 60]
            msub_v = mins_arr[:i][(mins_arr[:i] > 0) & (mins_arr[:i] < 60)]
            avg_m60 = float(np.mean(m60_v)) if len(m60_v) else 85.0
            avg_msub = float(np.mean(msub_v)) if len(msub_v) else 22.0
            xmins_90 = (p_60 * avg_m60 + p_sub * avg_msub) / 90.0

            tot_m = float(mins_arr[:i].sum())
            r5_s = max(0, i - 5)
            r5_m = float(mins_arr[r5_s:i].sum())
            starts_mask = mins_arr[:i] >= 60
            n_starts = float(starts_mask.sum())
            dc_hr = (float(dc_hit[:i][starts_mask].sum()) + 4.0 * pr["dc_hr"]) / (n_starts + 4.0) if pos != "GKP" else 0.0

            st = {
                "p_60": p_60, "p_sub": p_sub, "avg_m60": avg_m60, "xmins_90": xmins_90,
                "xg90": shrunk_rate_25(xg_arr[:i].sum(), tot_m, xg_arr[r5_s:i].sum(), r5_m, pr["xg"], 180.0),
                "xa90": shrunk_rate_25(xa_arr[:i].sum(), tot_m, xa_arr[r5_s:i].sum(), r5_m, pr["xa"], 180.0),
                "sv90": shrunk_rate_25(sv_arr[:i].sum(), tot_m, sv_arr[r5_s:i].sum(), r5_m, pr["sv"], 180.0),
                "bon90": shrunk_rate_25(bon_arr[:i].sum(), tot_m, bon_arr[r5_s:i].sum(), r5_m, pr["bon"], 270.0),
                "crd90": shrunk_rate_25(crd_arr[:i].sum(), tot_m, crd_arr[r5_s:i].sum(), r5_m, pr["crd"], 270.0),
                "dc_hr": dc_hr,
            }
            comp = _match_components(st, pos, was_home, att_mult, def_mult, lam_gc)
            rows.append({
                "gw": gw,
                "Pos": pos,
                **comp,
                "s_xpts": float(np.mean(v1_x_arr[:i])),
                "r5_xpts": float(np.mean(v1_x_arr[r5_s:i])),
                "ppg": float(np.mean(pts_arr[:i])),
                "frm": float(np.mean(pts_arr[r5_s:i])),
                "v1_fix_e": float(_v1_fix_edge(pos, opp_def_weak, opp_att_str)),
                "actual": float(pts_arr[i]),
            })

    bt_df = pd.DataFrame(rows)
    if len(bt_df) < 120 or bt_df["gw"].nunique() < 3:
        return {
            "v1_params": DEFAULT_V1_PARAMS,
            "ridge_model": None,
            "live_ratings": live_ratings,
            "live_lg_h": live_lg_h,
            "live_lg_a": live_lg_a,
            "leaderboard": pd.DataFrame(),
            "pos_accuracy": pd.DataFrame(),
            "v1_params_df": pd.DataFrame(),
            "ridge_coefs_df": pd.DataFrame(),
            "split_info": "Insufficient completed gameweeks (< 6) for full walk-forward backtest; using calibrated priors.",
        }

    gws_bt = sorted(bt_df["gw"].unique().tolist())
    split_gw = gws_bt[int(len(gws_bt) * 0.7)]
    tr = bt_df[bt_df["gw"] < split_gw].copy()
    te = bt_df[bt_df["gw"] >= split_gw].copy()

    def _fit_v1(train_df: pd.DataFrame) -> List[float]:
        res = minimize(
            lambda p: float(np.sqrt(np.mean((train_df["actual"].values - _v1_predict_vec(train_df, p)) ** 2)))
            + 0.015 * sum(x ** 2 for x in p[1:5]),
            x0=[0.65, 0.15, 0.42, 0.02, 0.04, 0.85],
            method="L-BFGS-B",
            bounds=[(-1.5, 2.0), (0, 1.2), (0, 1.2), (0, 1.2), (0, 1.2), (0, 1.2)],
        )
        return [float(x) for x in res.x]

    v1_tr_p = _fit_v1(tr)
    ridge_tr = RidgeCV(alphas=np.logspace(0.5, 3.5, 25)).fit(tr[RIDGE_FEATS].values, tr["actual"].values)

    p_naive_te = te["frm"].values
    p_v1_te = _v1_predict_vec(te, v1_tr_p)
    p_r25_te = np.maximum(0.0, ridge_tr.predict(te[RIDGE_FEATS].values))
    p_ens_te = 0.50 * p_v1_te + 0.50 * p_r25_te

    def _metrics(name: str, pred: np.ndarray) -> Dict[str, Any]:
        y = te["actual"].values
        err = y - pred
        return {
            "Model": name,
            "Test_RMSE": float(np.sqrt(np.mean(err ** 2))),
            "Test_MAE": float(np.mean(np.abs(err))),
            "Pearson_r": float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 1e-6 else 0.0,
            "Spearman_rho": float(spearmanr(y, pred).statistic) if np.std(pred) > 1e-6 else 0.0,
            "Mean_Bias": float(np.mean(pred - y)),
        }

    leaderboard = pd.DataFrame([
        _metrics("50/50 Ensemble (LIVE PRODUCTION)", p_ens_te),
        _metrics("V1 Calibrated", p_v1_te),
        _metrics("V2.5 Component Ridge", p_r25_te),
        _metrics("Naive Form-Only", p_naive_te),
    ]).sort_values("Test_RMSE").reset_index(drop=True)

    te["ens_pred"] = p_ens_te
    pos_rows = []
    for pn, g in te.groupby("Pos"):
        e = g["ens_pred"].values - g["actual"].values
        pos_rows.append({
            "Pos": pn,
            "Matches": len(g),
            "MAE": float(np.mean(np.abs(e))),
            "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "Bias_PredMinusAct": float(np.mean(e)),
        })
    pos_accuracy = pd.DataFrame(pos_rows)

    v1_live_p = _fit_v1(bt_df)
    ridge_live = RidgeCV(alphas=np.logspace(0.5, 3.5, 25)).fit(bt_df[RIDGE_FEATS].values, bt_df["actual"].values)

    v1_params_df = pd.DataFrame({
        "Parameter": ["Intercept (b0)", "Season_xPts", "Roll5_xPts", "Season_PPG", "Recent_Form", "Fixture_Damping (k_fix)"],
        "Train_Fit": v1_tr_p,
        "Full_Season_Live": v1_live_p,
    })
    ridge_coefs_df = pd.DataFrame({
        "Feature": ["Intercept"] + RIDGE_FEATS,
        "Learned_Weight": [float(ridge_live.intercept_)] + [float(c) for c in ridge_live.coef_],
    })

    return {
        "v1_params": v1_live_p,
        "ridge_model": ridge_live,
        "live_ratings": live_ratings,
        "live_lg_h": live_lg_h,
        "live_lg_a": live_lg_a,
        "leaderboard": leaderboard,
        "pos_accuracy": pos_accuracy,
        "v1_params_df": v1_params_df,
        "ridge_coefs_df": ridge_coefs_df,
        "split_info": f"Train: {len(tr)} matches (GW {gws_bt[0]}-{split_gw - 1}) | Unseen Test: {len(te)} matches (GW {split_gw}-{gws_bt[-1]})",
    }


# =============================================================================
# MASTER DATA PIPELINE & UNIFIED 6-GW PROJECTION BUILDER
# =============================================================================
def build_engine_state(
    league_id: int,
    odds_api_key: Optional[str] = None,
    market_weight: float = 0.75,
    raw_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    if raw_bundle is None:
        classic = session.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15).json()
        fixtures_df = pd.DataFrame(session.get("https://fantasy.premierleague.com/api/fixtures/", timeout=15).json())
        draft_boot = session.get("https://draft.premierleague.com/api/bootstrap-static", timeout=15).json()
        league_details = session.get(f"https://draft.premierleague.com/api/league/{league_id}/details", timeout=15).json()
        ownership_df = pd.DataFrame(
            session.get(f"https://draft.premierleague.com/api/league/{league_id}/element-status", timeout=15).json()["element_status"]
        )
    else:
        classic = raw_bundle["classic"]
        fixtures_df = raw_bundle["fixtures_df"].copy()
        draft_boot = raw_bundle["draft_boot"]
        league_details = raw_bundle["league_details"]
        ownership_df = raw_bundle["ownership_df"].copy()

    players = pd.DataFrame(classic["elements"])
    teams_df = pd.DataFrame(classic["teams"])
    draft_map = pd.DataFrame(draft_boot["elements"])[["code", "id"]].rename(columns={"id": "draft_id"})
    entries_df = pd.DataFrame(league_details["league_entries"])
    managers = entries_df[["entry_id", "entry_name"]].copy()

    players["Pos"] = players["element_type"].map(POS_MAP)
    df = (
        players
        .merge(draft_map, on="code", how="left")
        .merge(ownership_df[["element", "owner"]], left_on="draft_id", right_on="element", how="left")
        .merge(managers, left_on="owner", right_on="entry_id", how="left")
    )
    df["Owner Name"] = df["entry_name"].fillna("Free Agent")

    num_cols = [
        "minutes", "form", "points_per_game", "bonus", "yellow_cards", "red_cards",
        "expected_goals_per_90", "expected_assists_per_90",
        "expected_goals_conceded_per_90", "defensive_contribution_per_90", "saves_per_90",
        "now_cost", "selected_by_percent",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0.0)

    df["Price"] = df["now_cost"] / 10.0
    df["TSB_Pct"] = df["selected_by_percent"]
    df["news"] = df.get("news", pd.Series([""] * len(df))).fillna("").astype(str)
    df["Set_Pieces"] = df.apply(build_set_piece_badge, axis=1)

    id_to_short = teams_df.set_index("id")["short_name"].to_dict()
    df["Team"] = df["team"].map(id_to_short).fillna("UNK")
    df["Play_Prob"] = np.where(
        df["status"] == "a",
        1.0,
        pd.to_numeric(df.get("chance_of_playing_next_round", 0), errors="coerce").fillna(0.0) / 100.0,
    )

    upcoming = fixtures_df[(fixtures_df["finished"] == False) & (fixtures_df["event"].notna())].copy()
    next_gw = int(upcoming["event"].min()) if not upcoming.empty else 38
    gws_6 = [next_gw + i for i in range(6)]
    gws_4 = gws_6[:4]

    gw_dates: List[Optional[datetime]] = []
    for g in gws_6:
        sub_g = upcoming[upcoming["event"] == g]
        if not sub_g.empty and "kickoff_time" in sub_g.columns:
            kt = pd.to_datetime(sub_g["kickoff_time"], utc=True, errors="coerce").dropna()
            gw_dates.append(kt.min().to_pydatetime() if not kt.empty else None)
        else:
            gw_dates.append(None)
    ref_dt = gw_dates[0] if (gw_dates and gw_dates[0] is not None) else datetime.now(timezone.utc)

    if raw_bundle is not None and "hist_cache" in raw_bundle:
        hist_cache = raw_bundle["hist_cache"]
        past_cache = raw_bundle.get("past_cache", {})
    else:
        active_mask = (df["Owner Name"] != "Free Agent") | (df["minutes"] >= 90) | (df["form"] >= 1.5)
        fetch_ids = df.loc[active_mask, "id"].astype(int).tolist()

        def _fetch_summary(pid: int) -> Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]]]:
            try:
                data = session.get(f"https://fantasy.premierleague.com/api/element-summary/{pid}/", timeout=10).json()
                return pid, data.get("history", []), data.get("history_past", [])
            except Exception:
                return pid, [], []

        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(_fetch_summary, fetch_ids))
        hist_cache = {pid: h for pid, h, _ in results}
        past_cache = {pid: hp for pid, _, hp in results}

    pid_to_team = df.set_index("id")["team"].astype(int).to_dict()
    pid_to_pos = df.set_index("id")["Pos"].to_dict()
    team_ids = sorted(teams_df["id"].astype(int).unique().tolist())

    tm_df = build_team_match_xg_table(hist_cache, pid_to_team, fixtures_df)
    bt_out = fit_and_backtest_ensemble(hist_cache, pid_to_team, pid_to_pos, tm_df, team_ids)

    v1_p = bt_out["v1_params"]
    ridge_model = bt_out["ridge_model"]
    live_ratings = bt_out["live_ratings"]
    live_lg_h = bt_out["live_lg_h"]
    live_lg_a = bt_out["live_lg_a"]

    if raw_bundle is not None and "market_lambdas" in raw_bundle:
        market_lambdas = raw_bundle["market_lambdas"]
        market_df = raw_bundle.get("market_df", pd.DataFrame())
        odds_status = raw_bundle.get("odds_status", "Mock Odds")
    else:
        market_lambdas, market_df, odds_status = fetch_odds_api_gw1(
            odds_api_key, teams_df, upcoming, next_gw, session
        )

    team_gw_fixtures: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    gw1_fixture_lambdas: Dict[int, Dict[str, Any]] = {}

    for g in gws_6:
        sub_g = upcoming[upcoming["event"] == g]
        for _, m in sub_g.iterrows():
            fid = int(m.get("id", 0) or 0)
            th, ta = int(m["team_h"]), int(m["team_a"])
            mkt_pair = market_lambdas.get((th, ta)) if g == next_gw else None
            mw = market_weight if mkt_pair is not None else 0.0

            ah, dh, l_h_gf, l_h_gc, od_h, oa_h = _fixture_factors(
                th, ta, True, live_ratings, live_lg_h, live_lg_a, mkt_pair, mw
            )
            aa, da, l_a_gf, l_a_gc, od_a, oa_a = _fixture_factors(
                ta, th, False, live_ratings, live_lg_h, live_lg_a, mkt_pair, mw
            )
            team_gw_fixtures.setdefault((th, g), []).append({
                "fid": fid, "opp": ta, "opp_short": id_to_short.get(ta, "UNK"), "was_home": True,
                "att_mult": ah, "def_mult": dh, "lam_gf": l_h_gf, "lam_gc": l_h_gc,
                "opp_def_weak": od_h, "opp_att_str": oa_h,
            })
            team_gw_fixtures.setdefault((ta, g), []).append({
                "fid": fid, "opp": th, "opp_short": id_to_short.get(th, "UNK"), "was_home": False,
                "att_mult": aa, "def_mult": da, "lam_gf": l_a_gf, "lam_gc": l_a_gc,
                "opp_def_weak": od_a, "opp_att_str": oa_a,
            })
            if g == next_gw:
                gw1_fixture_lambdas[fid] = {
                    "fid": fid, "team_h": th, "team_a": ta,
                    "lam_h": l_h_gf, "lam_a": l_a_gf,
                    "source": "Market+xG" if mkt_pair else "xG Ratings",
                }

    price_ros_map: Dict[int, float] = {}
    for _, grp in df.groupby("Pos"):
        p_vals = grp["Price"].values
        p_lo, p_hi = float(np.percentile(p_vals, 25)), float(np.percentile(p_vals, 98))
        span = max(0.5, p_hi - p_lo)
        for pid_v, pr_v in zip(grp["id"].astype(int).values, p_vals):
            z = float(np.clip((pr_v - p_lo) / span, 0.0, 1.0))
            price_ros_map[int(pid_v)] = 2.40 + 3.00 * z

    p_gw6: Dict[int, List[float]] = {}
    p_gw1_if_plays: Dict[int, float] = {}
    p_gw1_fixtures: Dict[int, List[Dict[str, Any]]] = {}
    p_gw1_detail: Dict[int, Dict[str, Any]] = {}
    p_play_prob: Dict[int, float] = {}
    p_avail6: Dict[int, List[float]] = {}
    p_state_map: Dict[int, Dict[str, float]] = {}
    p_state_healthy_map: Dict[int, Dict[str, float]] = {}
    p_pos: Dict[int, str] = {}
    p_meta: Dict[int, Dict[str, Any]] = {}

    season_xpts_list, roll5_xpts_list, roll5_mins_list = [], [], []
    ros_list, fix1_list, fix4_list, fix6_list = [], [], [], []
    gw1_proj_list, proj4_list, proj6_list, luck_list, p60_list = [], [], [], [], []
    xmins_list, prior_ppg90_list, return_info_list = [], [], []

    kf = float(v1_p[5])

    for _, row in df.iterrows():
        pid = int(row["id"])
        pos = str(row["Pos"])
        tid = int(row["team"])
        status = str(row["status"])
        p1 = float(row["Play_Prob"])
        news_text = str(row["news"])
        set_pieces = str(row["Set_Pieces"])

        hist = hist_cache.get(pid, [])
        st = _compute_player_state_from_hist(hist, pos)
        prior_ppg90, prior_mins = extract_prior_season_ppg90(past_cache.get(pid, []))

        avail_vec, ret_info = compute_availability_ramp(status, p1, news_text, gw_dates, ref_dt)
        sample_ok = (float(row["minutes"]) >= 180) or (st["r5_mins"] >= 150)
        r5_eff = st["r5_xpts"] if st["r5_mins"] >= 90 else st["s_xpts"]

        stat_ros = (0.70 * st["s_xpts"] + 0.30 * r5_eff) if sample_ok else 0.0
        if prior_ppg90 > 0.5 and float(row["minutes"]) < 720:
            w_prior = float(np.clip((720.0 - float(row["minutes"])) / 720.0, 0.0, 0.45))
            if sample_ok:
                stat_ros = (1.0 - w_prior) * stat_ros + w_prior * (0.85 * prior_ppg90)
            elif float(row["minutes"]) >= 60 or status in ("i", "d"):
                stat_ros = w_prior * (0.85 * prior_ppg90)
        price_anchor = price_ros_map.get(pid, 3.0)
        ros_val = (0.88 * stat_ros + 0.12 * price_anchor) if (stat_ros > 0.0) else 0.0

        st_healthy = st
        if status in ("i", "s", "d") and st["r5_mins"] < 90 and st["tot_mins"] >= 180:
            st_healthy = dict(st)
            st_healthy["p_60"] = max(st["p_60"], min(0.92, float(row["minutes"]) / max(1.0, len(hist) * 90.0)))
            st_healthy["xmins_90"] = max(st["xmins_90"], (st_healthy["p_60"] * st["avg_m60"]) / 90.0)

        p_state_map[pid] = st
        p_state_healthy_map[pid] = st_healthy

        gw_pts_vec = []
        gw_fix_mults = []
        gw1_if_plays_val = 0.0
        gw1_det_agg = {
            "p_v1": 0.0, "p_r25": 0.0, "p_ens": 0.0,
            "comp": {f: 0.0 for f in RIDGE_FEATS},
            "n_matches": 0,
        }

        for w_idx, g in enumerate(gws_6):
            fix_list = team_gw_fixtures.get((tid, g), [])
            if not fix_list:
                gw_pts_vec.append(0.0)
                gw_fix_mults.append(0.0)
                continue

            w_pts_healthy = 0.0
            w_mult_sum = 0.0
            use_st = st if w_idx == 0 else st_healthy

            for fx in fix_list:
                f_fe = _v1_fix_edge(pos, fx["opp_def_weak"], fx["opp_att_str"])
                w_mult_sum += float(np.clip(1.0 + kf * f_fe, 0.65, 1.35))
                if sample_ok:
                    det = _predict_single_fixture_detailed(use_st, pos, fx, v1_p, ridge_model)
                    w_pts_healthy += det["p_ens"]
                    if w_idx == 0:
                        gw1_det_agg["p_v1"] += det["p_v1"]
                        gw1_det_agg["p_r25"] += det["p_r25"]
                        gw1_det_agg["p_ens"] += det["p_ens"]
                        gw1_det_agg["n_matches"] += 1
                        for k_c, v_c in det["comp"].items():
                            gw1_det_agg["comp"][k_c] += v_c

            gw_fix_mults.append(w_mult_sum)
            av = avail_vec[w_idx]
            if w_idx == 0:
                gw1_if_plays_val = w_pts_healthy
            gw_pts_vec.append(w_pts_healthy * av)

        fix1_m = gw_fix_mults[0]
        fix4_m = float(np.mean(gw_fix_mults[:4]))
        fix6_m = float(np.mean(gw_fix_mults))
        proj4 = float(sum(gw_pts_vec[:4]))
        proj6 = float(sum(gw_pts_vec))
        model_xmins = float(np.clip(st["xmins_90"] * 90.0 * p1, 0.0, 90.0))

        r5_conf = min(1.0, st["r5_mins"] / 270.0)
        base_xpts = (0.45 * r5_conf * st["r5_xpts"]) + ((1.0 - 0.45 * r5_conf) * st["s_xpts"])
        luck_gap = (float(row["form"]) - base_xpts) if (status == "a" and sample_ok) else 0.0

        p_gw6[pid] = gw_pts_vec
        p_gw1_if_plays[pid] = gw1_if_plays_val
        p_gw1_fixtures[pid] = team_gw_fixtures.get((tid, next_gw), [])
        p_gw1_detail[pid] = gw1_det_agg
        p_play_prob[pid] = p1
        p_avail6[pid] = avail_vec
        p_pos[pid] = pos
        p_meta[pid] = {
            "id": pid,
            "web_name": str(row["web_name"]),
            "Display_Name": str(row["web_name"]),
            "Pos": pos,
            "Team": str(row["Team"]),
            "team_id": tid,
            "status": status,
            "Owner": str(row["Owner Name"]),
            "Price": float(row["Price"]),
            "TSB_Pct": float(row["TSB_Pct"]),
            "Set_Pieces": set_pieces,
            "news": news_text,
            "Return_Info": ret_info,
            "Prior_PPG90": prior_ppg90,
            "Prior_Mins": prior_mins,
            "Model_xMins": model_xmins,
            "xMins": model_xmins,
            "Eye_Adj_Pct": 0.0,
            "Override_Note": "",
            "Is_Overridden": False,
            "Season_xPts": st["s_xpts"],
            "Roll5_xPts": st["r5_xpts"],
            "ROS": ros_val,
            "Raw_ROS": ros_val,
            "p_60": st["p_60"],
            "Fix1": fix1_m,
            "Fix4": fix4_m,
            "Fix6": fix6_m,
            "GW1_Proj": gw_pts_vec[0],
            "Raw_GW1_Proj": gw_pts_vec[0],
            "Proj_4GW": proj4,
            "Raw_Proj_4GW": proj4,
            "Proj_6GW": proj6,
            "form": float(row["form"]),
            "ppg": float(row["points_per_game"]),
            "Luck_Gap": luck_gap,
            "sample_ok": bool(sample_ok),
        }

        season_xpts_list.append(st["s_xpts"])
        roll5_xpts_list.append(st["r5_xpts"])
        roll5_mins_list.append(int(st["r5_mins"]))
        ros_list.append(ros_val)
        fix1_list.append(fix1_m)
        fix4_list.append(fix4_m)
        fix6_list.append(fix6_m)
        gw1_proj_list.append(gw_pts_vec[0])
        proj4_list.append(proj4)
        proj6_list.append(proj6)
        luck_list.append(luck_gap)
        p60_list.append(st["p_60"])
        xmins_list.append(model_xmins)
        prior_ppg90_list.append(prior_ppg90)
        return_info_list.append(ret_info)

    df["Display_Name"] = df["web_name"].astype(str)
    df["Season_xPts"] = season_xpts_list
    df["Roll5_xPts"] = roll5_xpts_list
    df["Roll5_Mins"] = roll5_mins_list
    df["ROS_Val"] = ros_list
    df["Raw_ROS"] = ros_list
    df["P60_Prob"] = p60_list
    df["Model_xMins"] = xmins_list
    df["xMins"] = xmins_list
    df["Eye_Adj_Pct"] = 0.0
    df["Is_Overridden"] = False
    df["Prior_PPG90"] = prior_ppg90_list
    df["Return_Info"] = return_info_list
    df["Fix1_Mult"] = fix1_list
    df["Fix4_Mult"] = fix4_list
    df["Fix6_Mult"] = fix6_list
    df["GW1_Proj"] = gw1_proj_list
    df["Raw_GW1_Proj"] = gw1_proj_list
    df["Proj_4GW"] = proj4_list
    df["Raw_Proj_4GW"] = proj4_list
    df["Proj_6GW"] = proj6_list
    df["Proj_Per_GW"] = df["Proj_4GW"] / 4.0
    df["Luck_Gap"] = luck_list

    _recompute_vorp_in_place(df, p_meta)

    league_teams = sorted([t for t in df["Owner Name"].unique() if t != "Free Agent"])
    rosters = {tm: set(df.loc[df["Owner Name"] == tm, "id"].astype(int)) for tm in league_teams}

    team_rat_rows = []
    for _, t in teams_df.iterrows():
        tid = int(t["id"])
        rt = live_ratings.get(tid, {"att_h": 1.0, "att_a": 1.0, "def_h": 1.0, "def_a": 1.0})
        team_rat_rows.append({
            "Team": t["short_name"],
            "Home_Att": rt["att_h"],
            "Away_Att": rt["att_a"],
            "Home_Def_Leak": rt["def_h"],
            "Away_Def_Leak": rt["def_a"],
            "Overall_Strength": ((rt["att_h"] + rt["att_a"]) / 2.0) / max(0.4, (rt["def_h"] + rt["def_a"]) / 2.0),
        })
    team_ratings_df = pd.DataFrame(team_rat_rows).sort_values("Overall_Strength", ascending=False).reset_index(drop=True)
    scoring_mode = str(league_details.get("league", {}).get("scoring", "c")).lower()

    return {
        "df": df,
        "teams_df": teams_df,
        "fixtures_df": fixtures_df,
        "upcoming_df": upcoming,
        "league_details": league_details,
        "entries_df": entries_df,
        "league_teams": league_teams,
        "rosters": rosters,
        "next_gw": next_gw,
        "gws_4": gws_4,
        "gws_6": gws_6,
        "scoring_mode": scoring_mode,
        "p_gw6": p_gw6,
        "p_gw1_if_plays": p_gw1_if_plays,
        "p_gw1_fixtures": p_gw1_fixtures,
        "p_gw1_detail": p_gw1_detail,
        "p_play_prob": p_play_prob,
        "p_avail6": p_avail6,
        "p_state_map": p_state_map,
        "p_state_healthy_map": p_state_healthy_map,
        "p_pos": p_pos,
        "p_meta": p_meta,
        "team_gw_fixtures": team_gw_fixtures,
        "gw1_fixture_lambdas": gw1_fixture_lambdas,
        "hist_cache": hist_cache,
        "past_cache": past_cache,
        "market_df": market_df,
        "odds_status": odds_status,
        "team_ratings_df": team_ratings_df,
        "backtest": bt_out,
        "active_overrides": {},
    }


def _recompute_vorp_in_place(df: pd.DataFrame, p_meta: Dict[int, Dict[str, Any]]) -> None:
    fa_healthy = df[(df["Owner Name"] == "Free Agent") & (df["status"] == "a")]
    baseline_map = fa_healthy.groupby("Pos")["Proj_Per_GW"].max().to_dict() if not fa_healthy.empty else {}
    df["Baseline"] = df["Pos"].map(baseline_map).fillna(0.0)
    df["VORP"] = df["Proj_Per_GW"] - df["Baseline"]
    for pid_v, vorp_v in zip(df["id"].astype(int).values, df["VORP"].values):
        p_meta[int(pid_v)]["VORP"] = float(vorp_v)


# =============================================================================
# HUMAN-IN-THE-LOOP "EYE TEST" OVERRIDE ENGINE (NON-DESTRUCTIVE, <50ms)
# =============================================================================
def apply_overrides(
    base_state: Dict[str, Any],
    overrides: Optional[Dict[int, Dict[str, Any]]],
) -> Dict[str, Any]:
    if not overrides:
        return base_state

    state = dict(base_state)
    df = base_state["df"].copy()
    p_gw6 = {k: list(v) for k, v in base_state["p_gw6"].items()}
    p_gw1_if_plays = dict(base_state["p_gw1_if_plays"])
    p_gw1_detail = {k: copy.deepcopy(v) for k, v in base_state["p_gw1_detail"].items()}
    p_play_prob = dict(base_state["p_play_prob"])
    p_meta = {k: dict(v) for k, v in base_state["p_meta"].items()}

    v1_p = base_state["backtest"]["v1_params"]
    ridge_model = base_state["backtest"]["ridge_model"]
    team_gw_fixtures = base_state["team_gw_fixtures"]
    gws_6 = base_state["gws_6"]

    pid_to_idx = {int(pid): idx for idx, pid in enumerate(df["id"].astype(int).values)}
    clean_overrides: Dict[int, Dict[str, Any]] = {}

    for raw_pid, ov in overrides.items():
        pid = int(raw_pid)
        if pid not in p_meta or pid not in pid_to_idx:
            continue
        meta = p_meta[pid]
        model_xm = float(meta["Model_xMins"])

        xm_val = ov.get("xmins")
        xm_changed = (xm_val is not None) and (not pd.isna(xm_val)) and (abs(float(xm_val) - model_xm) >= 1.0)
        eye_pct = float(np.clip(float(ov.get("eye_adj_pct", 0.0) or 0.0), -15.0, 15.0))
        eye_changed = abs(eye_pct) >= 0.5
        note = str(ov.get("note", "") or "").strip()
        apply_horizon = bool(ov.get("apply_to_horizon", True))

        if not xm_changed and not eye_changed:
            continue

        clean_overrides[pid] = {
            "xmins": float(np.clip(float(xm_val), 0.0, 90.0)) if xm_changed else None,
            "eye_adj_pct": eye_pct,
            "note": note,
            "apply_to_horizon": apply_horizon,
        }

        pos = meta["Pos"]
        tid = int(meta["team_id"])
        st = base_state["p_state_map"][pid]
        st_healthy = base_state["p_state_healthy_map"][pid]
        avail_vec = base_state["p_avail6"][pid]
        eye_mult = 1.0 + (eye_pct / 100.0)

        target_xm = clean_overrides[pid]["xmins"]
        if target_xm is not None:
            p60_o, _, _, _, play_prob_o = xmins_to_play_profile(target_xm)
            p_play_prob[pid] = play_prob_o
            meta["p_60"] = p60_o
            meta["xMins"] = target_xm

        gw_pts_vec = []
        gw1_if_plays_val = 0.0
        gw1_det_agg = {
            "p_v1": 0.0, "p_r25": 0.0, "p_ens": 0.0,
            "comp": {f: 0.0 for f in RIDGE_FEATS},
            "n_matches": 0,
        }

        for w_idx, g in enumerate(gws_6):
            fix_list = team_gw_fixtures.get((tid, g), [])
            if not fix_list:
                gw_pts_vec.append(0.0)
                continue

            w_xm_ov = target_xm if (target_xm is not None and (w_idx == 0 or apply_horizon)) else None
            use_st = st if w_idx == 0 else st_healthy
            w_pts = 0.0

            for fx in fix_list:
                det = _predict_single_fixture_detailed(use_st, pos, fx, v1_p, ridge_model, xmins_override=w_xm_ov)
                pts_adj = det["p_ens"] * eye_mult
                w_pts += pts_adj
                if w_idx == 0:
                    gw1_det_agg["p_v1"] += det["p_v1"]
                    gw1_det_agg["p_r25"] += det["p_r25"]
                    gw1_det_agg["p_ens"] += det["p_ens"]
                    gw1_det_agg["n_matches"] += 1
                    for k_c, v_c in det["comp"].items():
                        gw1_det_agg["comp"][k_c] += v_c

            if w_xm_ov is not None:
                if w_idx == 0:
                    gw1_if_plays_val = w_pts / max(0.05, p_play_prob[pid]) if p_play_prob[pid] > 0 else 0.0
                gw_pts_vec.append(w_pts)
            else:
                av = avail_vec[w_idx]
                if w_idx == 0:
                    gw1_if_plays_val = w_pts
                gw_pts_vec.append(w_pts * av)

        proj4 = float(sum(gw_pts_vec[:4]))
        proj6 = float(sum(gw_pts_vec))
        ros_new = float(meta["Raw_ROS"]) * (1.0 + 0.50 * (eye_pct / 100.0))
        if target_xm is not None and apply_horizon and target_xm > 0:
            xm_ros_scale = float(np.clip((target_xm / max(20.0, model_xm)) ** 0.35, 0.75, 1.25))
            ros_new *= xm_ros_scale

        p_gw6[pid] = gw_pts_vec
        p_gw1_if_plays[pid] = gw1_if_plays_val
        p_gw1_detail[pid] = gw1_det_agg
        meta["GW1_Proj"] = gw_pts_vec[0]
        meta["Proj_4GW"] = proj4
        meta["Proj_6GW"] = proj6
        meta["ROS"] = ros_new
        meta["Eye_Adj_Pct"] = eye_pct
        meta["Override_Note"] = note
        meta["Is_Overridden"] = True
        meta["Display_Name"] = f"{meta['web_name']} ✎"

        idx = pid_to_idx[pid]
        df.at[idx, "Display_Name"] = meta["Display_Name"]
        df.at[idx, "GW1_Proj"] = gw_pts_vec[0]
        df.at[idx, "Proj_4GW"] = proj4
        df.at[idx, "Proj_6GW"] = proj6
        df.at[idx, "Proj_Per_GW"] = proj4 / 4.0
        df.at[idx, "ROS_Val"] = ros_new
        df.at[idx, "xMins"] = meta["xMins"]
        df.at[idx, "Eye_Adj_Pct"] = eye_pct
        df.at[idx, "Is_Overridden"] = True

    _recompute_vorp_in_place(df, p_meta)

    state["df"] = df
    state["p_gw6"] = p_gw6
    state["p_gw1_if_plays"] = p_gw1_if_plays
    state["p_gw1_detail"] = p_gw1_detail
    state["p_play_prob"] = p_play_prob
    state["p_meta"] = p_meta
    state["active_overrides"] = clean_overrides
    return state


# =============================================================================
# GLASS-BOX PLAYER BREAKDOWN & 6-GW SCHEDULE INSPECTOR
# =============================================================================
def get_player_breakdown(state: Dict[str, Any], pid: int) -> Dict[str, Any]:
    pid = int(pid)
    meta = state["p_meta"][pid]
    det = state["p_gw1_detail"][pid]
    ridge_model = state["backtest"]["ridge_model"]
    tid = int(meta["team_id"])
    gws_6 = state["gws_6"]
    team_gw_fixtures = state["team_gw_fixtures"]
    p_gw6 = state["p_gw6"][pid]
    avail6 = state["p_avail6"][pid]

    comp_rows = []
    coefs = dict(zip(RIDGE_FEATS, ridge_model.coef_)) if ridge_model is not None else {f: 1.0 for f in RIDGE_FEATS}
    intercept = float(ridge_model.intercept_) if ridge_model is not None else 0.0

    for feat in RIDGE_FEATS:
        raw_val = float(det["comp"].get(feat, 0.0))
        w = float(coefs.get(feat, 0.0))
        comp_rows.append({
            "Component": COMP_LABELS.get(feat, feat),
            "Physical_Expected_Pts": raw_val,
            "Ridge_Weight": w,
            "Weighted_Contribution": raw_val * w,
        })
    comp_rows.append({
        "Component": "Ridge Intercept (Baseline)",
        "Physical_Expected_Pts": 0.0,
        "Ridge_Weight": intercept,
        "Weighted_Contribution": intercept * max(1, det.get("n_matches", 1)),
    })

    sched_rows = []
    ov = state.get("active_overrides", {}).get(pid, {})
    has_xm_ov = ov.get("xmins") is not None
    apply_hor = bool(ov.get("apply_to_horizon", True))

    for w_idx, g in enumerate(gws_6):
        fx_list = team_gw_fixtures.get((tid, g), [])
        if not fx_list:
            sched_rows.append({
                "GW": f"GW {g}", "Opponent": "BLANK", "Att_Mult": 0.0, "Def_Mult": 0.0,
                "Team_xG": 0.0, "Team_CS%": 0.0, "Avail%": 0.0, "Proj_Pts": 0.0,
            })
            continue
        opp_str = " + ".join(
            f"{fx['opp_short']} ({'H' if fx['was_home'] else 'A'})" for fx in fx_list
        )
        att_m = float(np.mean([fx["att_mult"] for fx in fx_list]))
        def_m = float(np.mean([fx["def_mult"] for fx in fx_list]))
        t_xg = float(sum(fx["lam_gf"] for fx in fx_list))
        t_cs = float(np.mean([np.exp(-fx["lam_gc"]) * 100.0 for fx in fx_list]))
        av_pct = (state["p_play_prob"][pid] * 100.0) if (has_xm_ov and (w_idx == 0 or apply_hor)) else (avail6[w_idx] * 100.0)
        sched_rows.append({
            "GW": f"GW {g}",
            "Opponent": opp_str,
            "Att_Mult": att_m,
            "Def_Mult": def_m,
            "Team_xG": t_xg,
            "Team_CS%": t_cs,
            "Avail%": av_pct,
            "Proj_Pts": float(p_gw6[w_idx]),
        })

    return {
        "meta": meta,
        "v1_gw1_healthy": float(det["p_v1"]),
        "r25_gw1_healthy": float(det["p_r25"]),
        "ens_gw1_healthy": float(det["p_ens"]),
        "components_df": pd.DataFrame(comp_rows),
        "schedule_df": pd.DataFrame(sched_rows),
    }


# =============================================================================
# 6-GW SPLIT FIXTURE TICKER (ATTACK vs. DEFENSE) & FIXTURE SWING STASH RADAR
# =============================================================================
def build_fixture_ticker(state: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    teams_df = state["teams_df"]
    gws_6 = state["gws_6"]
    team_gw_fixtures = state["team_gw_fixtures"]

    att_labels, att_scores = [], []
    def_labels, def_scores = [], []

    for _, t in teams_df.iterrows():
        tid = int(t["id"])
        short = str(t["short_name"])
        a_lab: Dict[str, Any] = {"Team": short}
        a_sc: Dict[str, Any] = {"Team": short}
        d_lab: Dict[str, Any] = {"Team": short}
        d_sc: Dict[str, Any] = {"Team": short}

        a_vals, d_vals = [], []
        for g in gws_6:
            col = f"GW {g}"
            fx_list = team_gw_fixtures.get((tid, g), [])
            if not fx_list:
                a_lab[col], d_lab[col] = "BLANK", "BLANK"
                a_sc[col], d_sc[col] = 0.50, 0.50
                a_vals.append(0.50)
                d_vals.append(0.50)
            else:
                lbl = " / ".join(
                    f"{fx['opp_short']} ({'H' if fx['was_home'] else 'A'})" for fx in fx_list
                )
                a_ease = float(sum(fx["att_mult"] for fx in fx_list))
                d_ease = float(sum(1.0 / max(0.55, fx["def_mult"]) for fx in fx_list))
                a_lab[col], d_lab[col] = lbl, lbl
                a_sc[col], d_sc[col] = a_ease, d_ease
                a_vals.append(a_ease)
                d_vals.append(d_ease)

        a_lab["Avg_4GW"] = float(np.mean(a_vals[:4]))
        a_lab["Avg_6GW"] = float(np.mean(a_vals))
        a_sc["Avg_4GW"] = a_lab["Avg_4GW"]
        a_sc["Avg_6GW"] = a_lab["Avg_6GW"]

        d_lab["Avg_4GW"] = float(np.mean(d_vals[:4]))
        d_lab["Avg_6GW"] = float(np.mean(d_vals))
        d_sc["Avg_4GW"] = d_lab["Avg_4GW"]
        d_sc["Avg_6GW"] = d_lab["Avg_6GW"]

        att_labels.append(a_lab)
        att_scores.append(a_sc)
        def_labels.append(d_lab)
        def_scores.append(d_sc)

    att_lab_df = pd.DataFrame(att_labels).sort_values("Avg_6GW", ascending=False).reset_index(drop=True)
    att_sc_df = pd.DataFrame(att_scores).set_index("Team").loc[att_lab_df["Team"]].reset_index()

    def_lab_df = pd.DataFrame(def_labels).sort_values("Avg_6GW", ascending=False).reset_index(drop=True)
    def_sc_df = pd.DataFrame(def_scores).set_index("Team").loc[def_lab_df["Team"]].reset_index()

    return {
        "att_labels": att_lab_df,
        "att_scores": att_sc_df,
        "def_labels": def_lab_df,
        "def_scores": def_sc_df,
    }


def find_fixture_swing_stashes(state: Dict[str, Any], top_n: int = 12) -> pd.DataFrame:
    df = state["df"]
    gws_6 = state["gws_6"]
    team_gw_fixtures = state["team_gw_fixtures"]
    p_gw6 = state["p_gw6"]
    kf = float(state["backtest"]["v1_params"][5])

    fa = df[(df["Owner Name"] == "Free Agent") & (df["status"] == "a") & ((df["minutes"] >= 180) | (df["Roll5_Mins"] >= 150))]
    rows = []
    for _, r in fa.iterrows():
        pid = int(r["id"])
        tid = int(r["team"])
        pos = str(r["Pos"])
        mults = []
        for g in gws_6:
            fx_list = team_gw_fixtures.get((tid, g), [])
            if not fx_list:
                mults.append(0.0)
            else:
                m_sum = sum(float(np.clip(1.0 + kf * _v1_fix_edge(pos, fx["opp_def_weak"], fx["opp_att_str"]), 0.65, 1.35)) for fx in fx_list)
                mults.append(m_sum)
        f12 = float(np.mean(mults[:2]))
        f36 = float(np.mean(mults[2:6]))
        swing = f36 - f12
        pts_36 = float(sum(p_gw6[pid][2:6]))
        if swing >= 0.06 and f36 >= 1.03 and pts_36 >= 10.5:
            rows.append({
                "Player": r["Display_Name"],
                "Pos": pos,
                "Team": r["Team"],
                "Set_Pieces": r["Set_Pieces"],
                "GW1_2_Fix": f12,
                "GW3_6_Fix": f36,
                "Fixture_Swing": swing,
                "GW3_6_Proj": pts_36,
                "ROS": float(r["ROS_Val"]),
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["GW3_6_Proj", "Fixture_Swing"], ascending=[False, False]).head(top_n).reset_index(drop=True)


# =============================================================================
# LINEUP OPTIMIZER & HORIZON SIMULATOR
# =============================================================================
def optimize_lineup(
    state: Dict[str, Any],
    team_name: str,
    custom_roster_ids: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, float]:
    df = state["df"]
    if custom_roster_ids is not None:
        sq = df[df["id"].astype(int).isin(custom_roster_ids)].copy()
    else:
        sq = df[df["Owner Name"] == team_name].copy()
    sq = sq.sort_values(["GW1_Proj", "VORP"], ascending=[False, False])
    gkps, defs = sq[sq["Pos"] == "GKP"], sq[sq["Pos"] == "DEF"]
    mids, fwds = sq[sq["Pos"] == "MID"], sq[sq["Pos"] == "FWD"]

    best_score, best_form, best_xi = -1.0, "N/A", None
    for d, m, f in VALID_FORMATIONS:
        if len(gkps) >= 1 and len(defs) >= d and len(mids) >= m and len(fwds) >= f:
            xi = pd.concat([gkps.head(1), defs.head(d), mids.head(m), fwds.head(f)])
            score = float(xi["GW1_Proj"].sum())
            if score > best_score:
                best_score, best_form, best_xi = score, f"{d}-{m}-{f}", xi

    if best_xi is None:
        return pd.DataFrame(), pd.DataFrame(), "N/A", 0.0

    bench = sq[~sq["id"].isin(set(best_xi["id"]))].copy()
    bench = pd.concat([
        bench[bench["Pos"] == "GKP"],
        bench[bench["Pos"] != "GKP"].sort_values(["GW1_Proj", "VORP"], ascending=[False, False]),
    ])

    best_xi = best_xi.copy()
    best_xi["_ord"] = best_xi["Pos"].map(POS_ORDER)
    best_xi = best_xi.sort_values(["_ord", "GW1_Proj"], ascending=[True, False]).drop(columns="_ord")
    return best_xi.reset_index(drop=True), bench.reset_index(drop=True), best_form, best_score


def sim_xi_horizon(state: Dict[str, Any], roster_ids: set, n_weeks: int = 4) -> float:
    p_gw6, p_pos = state["p_gw6"], state["p_pos"]
    total = 0.0
    for w in range(n_weeks):
        by_pos: Dict[str, List[float]] = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
        for pid in roster_ids:
            by_pos[p_pos[pid]].append(p_gw6[pid][w])
        for k in by_pos:
            by_pos[k].sort(reverse=True)
        best_w = 0.0
        for d, m, f in VALID_FORMATIONS:
            if len(by_pos["GKP"]) >= 1 and len(by_pos["DEF"]) >= d and len(by_pos["MID"]) >= m and len(by_pos["FWD"]) >= f:
                s = by_pos["GKP"][0] + sum(by_pos["DEF"][:d]) + sum(by_pos["MID"][:m]) + sum(by_pos["FWD"][:f])
                if s > best_w:
                    best_w = s
        total += best_w
    return float(total)


def sim_xi_weekly_breakdown(state: Dict[str, Any], roster_ids: set, n_weeks: int = 4) -> List[float]:
    p_gw6, p_pos = state["p_gw6"], state["p_pos"]
    out = []
    for w in range(n_weeks):
        by_pos: Dict[str, List[float]] = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
        for pid in roster_ids:
            by_pos[p_pos[pid]].append(p_gw6[pid][w])
        for k in by_pos:
            by_pos[k].sort(reverse=True)
        best_w = 0.0
        for d, m, f in VALID_FORMATIONS:
            if len(by_pos["GKP"]) >= 1 and len(by_pos["DEF"]) >= d and len(by_pos["MID"]) >= m and len(by_pos["FWD"]) >= f:
                s = by_pos["GKP"][0] + sum(by_pos["DEF"][:d]) + sum(by_pos["MID"][:m]) + sum(by_pos["FWD"][:f])
                if s > best_w:
                    best_w = s
        out.append(float(best_w))
    return out


# =============================================================================
# CORRELATED MATCH-LEVEL MONTE CARLO SIMULATOR (CLASSIC & H2H AUTO-DETECT)
# =============================================================================
def run_correlated_monte_carlo(
    state: Dict[str, Any],
    my_team: str,
    n_sims: int = 5000,
    rng_seed: int = 42,
    custom_my_roster: Optional[set] = None,
) -> Dict[str, Any]:
    p_gw6 = state["p_gw6"]
    p_gw1_if_plays = state["p_gw1_if_plays"]
    p_gw1_fixtures = state["p_gw1_fixtures"]
    p_play_prob = state["p_play_prob"]
    p_pos = state["p_pos"]
    p_meta = state["p_meta"]
    rosters = dict(state["rosters"])
    if custom_my_roster is not None:
        rosters[my_team] = set(custom_my_roster)

    league_teams = state["league_teams"]
    entries_df = state["entries_df"]
    league_details = state["league_details"]
    next_gw = state["next_gw"]

    id_to_name = dict(zip(entries_df["id"], entries_df["entry_name"]))
    scoring_mode = state["scoring_mode"]

    h2h_opp = None
    my_le_ids = entries_df.loc[entries_df["entry_name"] == my_team, "id"].tolist()
    if scoring_mode == "h" and my_le_ids:
        my_le = my_le_ids[0]
        for m in league_details.get("matches", []):
            if int(m.get("event", -1)) == next_gw:
                if m.get("league_entry_1") == my_le:
                    h2h_opp = id_to_name.get(m.get("league_entry_2"))
                elif m.get("league_entry_2") == my_le:
                    h2h_opp = id_to_name.get(m.get("league_entry_1"))
    is_h2h = (scoring_mode == "h") and (h2h_opp is not None)

    match_rng = np.random.default_rng(rng_seed)
    sim_fixture_goals: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for fid, info in state["gw1_fixture_lambdas"].items():
        tempo = match_rng.gamma(shape=64.0, scale=1.0 / 64.0, size=n_sims)
        gh = match_rng.poisson(np.maximum(0.05, info["lam_h"] * tempo))
        ga = match_rng.poisson(np.maximum(0.05, info["lam_a"] * tempo))
        sim_fixture_goals[fid] = (gh, ga)

    player_sim_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def get_player_draws(pid: int) -> Tuple[np.ndarray, np.ndarray]:
        if pid in player_sim_cache:
            return player_sim_cache[pid]

        mu = p_gw1_if_plays[pid]
        prob = p_play_prob[pid]
        fix_list = p_gw1_fixtures.get(pid, [])
        if mu <= 0.05 or prob <= 0.0 or not fix_list:
            player_sim_cache[pid] = (np.zeros(n_sims), np.zeros(n_sims, dtype=bool))
            return player_sim_cache[pid]

        pos = p_pos[pid]
        p_rng = np.random.default_rng(rng_seed + int(pid) * 997)
        plays = p_rng.random(n_sims) < prob
        p60_cond = float(np.clip(p_meta[pid]["p_60"] / max(0.25, prob), 0.55, 0.98))
        plays_60 = plays & (p_rng.random(n_sims) < p60_cond)

        def_pts = np.zeros(n_sims)
        gf_boost = np.ones(n_sims)

        for fx in fix_list:
            fid = fx["fid"]
            if fid not in sim_fixture_goals:
                continue
            gh, ga = sim_fixture_goals[fid]
            team_gf = gh if fx["was_home"] else ga
            team_ga = ga if fx["was_home"] else gh

            if CS_PTS[pos] > 0:
                def_pts += np.where(plays_60 & (team_ga == 0), float(CS_PTS[pos]), 0.0)
            if pos in ("GKP", "DEF"):
                def_pts -= np.where(plays_60, (team_ga // 2).astype(float), 0.0)

            lam_gf = max(0.35, fx["lam_gf"])
            if pos in ("MID", "FWD"):
                gf_boost *= np.clip(0.75 + 0.25 * (team_gf / lam_gf), 0.65, 1.80)
            elif pos == "DEF":
                gf_boost *= np.clip(0.90 + 0.10 * (team_gf / lam_gf), 0.85, 1.35)

        gf_mean = float(np.mean(gf_boost))
        if gf_mean > 0:
            gf_boost = gf_boost / gf_mean

        exp_def_if_plays = float(np.mean(def_pts[plays])) if np.any(plays) else 0.0
        rem_mu = max(0.35, mu - exp_def_if_plays)

        target_sd = POS_STD[pos] * np.sqrt(np.clip(mu / 3.5, 0.5, 2.2))
        def_var = float(np.var(def_pts[plays])) if np.any(plays) else 0.0
        rem_sd = float(np.sqrt(max(0.65, target_sd ** 2 - def_var)))

        k_shape = (rem_mu / rem_sd) ** 2
        scale = (rem_sd ** 2) / rem_mu
        rem_draw = p_rng.gamma(k_shape, scale, size=n_sims) * gf_boost
        if np.any(plays):
            rem_draw *= rem_mu / max(1e-6, float(np.mean(rem_draw[plays])))

        total_pts = np.where(plays, np.maximum(0.0, def_pts + rem_draw), 0.0)
        player_sim_cache[pid] = (total_pts, plays)
        return player_sim_cache[pid]

    def pick_gw1_ids(roster_ids: set) -> Tuple[List[int], List[int], List[int], str]:
        by_pos = {
            p: sorted([pid for pid in roster_ids if p_pos[pid] == p], key=lambda x: p_gw6[x][0], reverse=True)
            for p in ["GKP", "DEF", "MID", "FWD"]
        }
        best_s, best_xi, best_f = -1.0, [], "N/A"
        for d, m, f in VALID_FORMATIONS:
            if len(by_pos["GKP"]) >= 1 and len(by_pos["DEF"]) >= d and len(by_pos["MID"]) >= m and len(by_pos["FWD"]) >= f:
                xi = by_pos["GKP"][:1] + by_pos["DEF"][:d] + by_pos["MID"][:m] + by_pos["FWD"][:f]
                s = sum(p_gw6[pid][0] for pid in xi)
                if s > best_s:
                    best_s, best_xi, best_f = s, xi, f"{d}-{m}-{f}"
        bench = [pid for pid in roster_ids if pid not in set(best_xi)]
        bench_gkp = [pid for pid in bench if p_pos[pid] == "GKP"]
        bench_out = sorted([pid for pid in bench if p_pos[pid] != "GKP"], key=lambda x: p_gw6[x][0], reverse=True)
        return best_xi, bench_gkp, bench_out, best_f

    def sim_team(
        roster_ids: set,
        custom_xi: Optional[List[int]] = None,
        custom_bout: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, List[int], List[int], str]:
        xi, b_gkp, b_out, form_str = pick_gw1_ids(roster_ids)
        if custom_xi is not None:
            xi = custom_xi
        if custom_bout is not None:
            b_out = custom_bout

        total = np.zeros(n_sims)
        gk_pts, gk_plays = get_player_draws(xi[0])
        if b_gkp:
            bgk_pts, _ = get_player_draws(b_gkp[0])
            total += np.where(gk_plays, gk_pts, bgk_pts)
        else:
            total += gk_pts

        missed_cnt = np.zeros(n_sims, dtype=int)
        for pid in xi[1:]:
            pts, plays = get_player_draws(pid)
            total += pts
            missed_cnt += (~plays).astype(int)

        for sub_idx, pid in enumerate(b_out):
            sub_pts, _ = get_player_draws(pid)
            total += np.where(missed_cnt > sub_idx, sub_pts, 0.0)

        return total, xi, b_out, form_str

    sim_scores: Dict[str, np.ndarray] = {}
    team_xi_info: Dict[str, Tuple[List[int], List[int], str]] = {}
    for tm in league_teams:
        sc, xi_ids, b_out_ids, f_str = sim_team(rosters[tm])
        sim_scores[tm] = sc
        team_xi_info[tm] = (xi_ids, b_out_ids, f_str)

    my_sc = sim_scores[my_team]
    all_mat = np.vstack([sim_scores[tm] for tm in league_teams])
    ranks_mat = np.argsort(np.argsort(-all_mat, axis=0), axis=0) + 1
    my_idx = league_teams.index(my_team)
    leader_mean = max(float(np.mean(sim_scores[tm])) for tm in league_teams)

    cl_rows = []
    for i, tm in enumerate(league_teams):
        sc = sim_scores[tm]
        cl_rows.append({
            "Team": tm + (" (YOU)" if tm == my_team else ""),
            "Raw_Team": tm,
            "Mean_Pts": float(np.mean(sc)),
            "vs_Leader": float(np.mean(sc) - leader_mean),
            "Exp_Rank": float(np.mean(ranks_mat[i])),
            "Top_Score%": float(np.mean(ranks_mat[i] == 1) * 100.0),
            "Top2%": float(np.mean(ranks_mat[i] <= 2) * 100.0),
            "Floor(P10)": float(np.percentile(sc, 10)),
            "Ceil(P90)": float(np.percentile(sc, 90)),
        })
    classic_df = pd.DataFrame(cl_rows).sort_values("Mean_Pts", ascending=False).reset_index(drop=True)

    h2h_rows = []
    for riv in [t for t in league_teams if t != my_team]:
        rv_sc = sim_scores[riv]
        win_p = float(np.mean(my_sc > rv_sc) * 100.0)
        tie_p = float(np.mean(np.isclose(my_sc, rv_sc, atol=0.5)) * 100.0)
        h2h_rows.append({
            "Opponent": riv + (" [H2H OPP]" if riv == h2h_opp else ""),
            "Raw_Opp": riv,
            "Your_Win%": win_p,
            "Tie%": tie_p,
            "Loss%": max(0.0, 100.0 - win_p - tie_p),
            "Your_Mean": float(np.mean(my_sc)),
            "Opp_Mean": float(np.mean(rv_sc)),
            "Your_Floor(P10)": float(np.percentile(my_sc, 10)),
            "Your_Ceil(P90)": float(np.percentile(my_sc, 90)),
            "Opp_Ceil(P90)": float(np.percentile(rv_sc, 90)),
        })
    h2h_df = pd.DataFrame(h2h_rows)

    swap_rows = []
    my_xi_ids, my_bout_ids, _ = team_xi_info[my_team]
    base_top = float(np.mean(ranks_mat[my_idx] == 1) * 100.0)
    h2h_win_pct = float(np.mean(my_sc > sim_scores[h2h_opp]) * 100.0) if is_h2h else None

    if my_bout_ids and p_gw6[my_bout_ids[0]][0] > 0.35:
        sub1 = my_bout_ids[0]
        for st_id in sorted(my_xi_ids[1:], key=lambda pid: p_gw6[pid][0])[:2]:
            cand_xi = [sub1 if x == st_id else x for x in my_xi_ids]
            d_c = sum(1 for x in cand_xi if p_pos[x] == "DEF")
            m_c = sum(1 for x in cand_xi if p_pos[x] == "MID")
            f_c = sum(1 for x in cand_xi if p_pos[x] == "FWD")
            if (d_c, m_c, f_c) in VALID_FORMATIONS:
                cand_sc, _, _, _ = sim_team(rosters[my_team], cand_xi, [st_id] + my_bout_ids[1:])
                cand_mat = all_mat.copy()
                cand_mat[my_idx] = cand_sc
                cand_top = float(np.mean(np.argmax(cand_mat, axis=0) == my_idx) * 100.0)
                rec: Dict[str, Any] = {
                    "Bench_Out": f"{p_meta[st_id]['Display_Name']} ({p_meta[st_id]['status']})",
                    "Start_In": f"{p_meta[sub1]['Display_Name']} ({p_meta[sub1]['status']})",
                    "Mean_Delta": float(np.mean(cand_sc) - np.mean(my_sc)),
                    "TopScore%_Delta": cand_top - base_top,
                    "Ceil(P90)_Delta": float(np.percentile(cand_sc, 90) - np.percentile(my_sc, 90)),
                }
                if is_h2h and h2h_opp:
                    cand_win = float(np.mean(cand_sc > sim_scores[h2h_opp]) * 100.0)
                    rec["H2H_Win%_Delta"] = cand_win - (h2h_win_pct or 0.0)
                swap_rows.append(rec)

    if is_h2h and h2h_win_pct is not None:
        if h2h_win_pct >= 60.0:
            stance = f"FAVORED vs. {h2h_opp} ({h2h_win_pct:.1f}% Win Prob) — Lock in high-floor nailed starters; avoid risky punts."
        elif h2h_win_pct <= 45.0:
            stance = f"UNDERDOG vs. {h2h_opp} ({h2h_win_pct:.1f}% Win Prob) — Lean toward higher-variance attacking upside over low-ceiling DEFs."
        else:
            stance = f"TOSS-UP vs. {h2h_opp} ({h2h_win_pct:.1f}% Win Prob) — Maximize pure Expected Points (EV); start your Optimal XI."
    else:
        if next_gw >= 33:
            stance = f"Classic Late-Season (GW {next_gw}): Maximize EV unless chasing 1st place in the final stretch."
        else:
            stance = f"Classic Scoring (GW {next_gw}): Maximize pure Expected Points (EV) — start your Optimal XI and ignore variance gimmicks."

    return {
        "is_h2h": is_h2h,
        "h2h_opp": h2h_opp,
        "h2h_win_pct": h2h_win_pct,
        "my_mean": float(np.mean(my_sc)),
        "my_floor": float(np.percentile(my_sc, 10)),
        "my_ceil": float(np.percentile(my_sc, 90)),
        "my_top_score_pct": base_top,
        "classic_df": classic_df,
        "h2h_df": h2h_df,
        "swap_df": pd.DataFrame(swap_rows),
        "stance": stance,
        "sim_scores": sim_scores,
    }


# =============================================================================
# WAIVER SUITE + MULTI-MOVE WAIVER QUEUE SIMULATOR
# =============================================================================
def run_waiver_suite(
    state: Dict[str, Any],
    my_team: str,
    protect_players: Optional[List[str]] = None,
    protect_injured_min_xpts: float = 3.2,
    enable_ros_guard: bool = True,
    ros_weight: float = 2.5,
    max_ros_downgrade: float = 0.50,
) -> Dict[str, Any]:
    df = state["df"]
    p_gw6 = state["p_gw6"]
    p_pos = state["p_pos"]
    p_meta = state["p_meta"]
    rosters = state["rosters"]
    league_teams = state["league_teams"]
    entries_df = state["entries_df"]
    league_details = state["league_details"]
    protect_set = set(protect_players or [])

    def is_protected(pid: int) -> bool:
        meta = p_meta[pid]
        if meta["web_name"] in protect_set:
            return True
        if meta["status"] in ("i", "s", "d") and max(meta["Season_xPts"], meta["ROS"]) >= protect_injured_min_xpts:
            return True
        return False

    sample_ok = (df["minutes"] >= 180) | (df["Roll5_Mins"] >= 150) | (df["Is_Overridden"] == True)
    fa_df = df[(df["Owner Name"] == "Free Agent") & (df["status"] == "a") & sample_ok].copy()
    top_fa_by_pos = {
        pos: fa_df[fa_df["Pos"] == pos].sort_values("Proj_4GW", ascending=False).head(14)["id"].astype(int).tolist()
        for pos in ["GKP", "DEF", "MID", "FWD"]
    }

    def best_moves_for_team(team_name: str, top_n: int = 15) -> pd.DataFrame:
        base4 = sim_xi_horizon(state, rosters[team_name], 4)
        base1 = sim_xi_horizon(state, rosters[team_name], 1)
        rows = []
        for drop_id in rosters[team_name]:
            if team_name == my_team and is_protected(drop_id):
                continue
            if team_name != my_team and p_meta[drop_id]["status"] in ("i", "s", "d") and max(p_meta[drop_id]["Season_xPts"], p_meta[drop_id]["ROS"]) >= protect_injured_min_xpts:
                continue
            pos = p_pos[drop_id]
            drop_ros = p_meta[drop_id]["ROS"]
            for add_id in top_fa_by_pos[pos]:
                ros_delta = p_meta[add_id]["ROS"] - drop_ros
                if enable_ros_guard and ros_delta < -max_ros_downgrade:
                    continue
                new_r = (rosters[team_name] - {drop_id}) | {add_id}
                g4 = sim_xi_horizon(state, new_r, 4) - base4
                net_score = g4 + (ros_weight * ros_delta if enable_ros_guard else 0.0)
                if g4 > 0.20 and net_score > 0.25:
                    sp = p_meta[add_id]["Set_Pieces"]
                    rows.append({
                        "Pos": pos,
                        "Drop": f"{p_meta[drop_id]['Display_Name']} ({p_meta[drop_id]['status']})",
                        "Add_FA": f"{p_meta[add_id]['Display_Name']} ({p_meta[add_id]['Team']})",
                        "Set_Pieces": sp,
                        "Add_ID": add_id,
                        "Drop_ID": drop_id,
                        "Net_Score": net_score,
                        "4GW_XI_Gain": g4,
                        "ROS_Delta": ros_delta,
                        "GW1_XI_Gain": sim_xi_horizon(state, new_r, 1) - base1,
                        "FA_4GW_Pts": p_meta[add_id]["Proj_4GW"],
                        "FA_Fix4": p_meta[add_id]["Fix4"],
                    })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("Net_Score", ascending=False).head(top_n).reset_index(drop=True)

    my_waivers = best_moves_for_team(my_team, top_n=15)

    gkp_rot_rows = []
    my_gkps = sorted([pid for pid in rosters[my_team] if p_pos[pid] == "GKP"], key=lambda x: sum(p_gw6[x]), reverse=True)
    if my_gkps:
        gk1 = my_gkps[0]
        gk2_curr = my_gkps[1] if len(my_gkps) > 1 else None
        v1 = p_gw6[gk1]
        solo_6 = sum(v1)
        curr_pair_6 = sum(max(v1[w], p_gw6[gk2_curr][w]) for w in range(6)) if gk2_curr else solo_6
        for cid in ([gk2_curr] if gk2_curr else []) + top_fa_by_pos["GKP"]:
            v2 = p_gw6[cid]
            pair_6 = sum(max(v1[w], v2[w]) for w in range(6))
            gkp_rot_rows.append({
                "Primary_GKP": p_meta[gk1]["Display_Name"],
                "Partner_GKP": f"{p_meta[cid]['Display_Name']} ({'CURRENT' if cid == gk2_curr else p_meta[cid]['Team']})",
                "Pair_6GW_Pts": pair_6,
                "Gain_vs_Current": pair_6 - curr_pair_6,
                "Gain_vs_Solo": pair_6 - solo_6,
                "Partner_Starts_of_6": sum(1 for w in range(6) if v2[w] > v1[w]),
                "Partner_Fix6": p_meta[cid]["Fix6"],
            })
    gkp_rot_df = (
        pd.DataFrame(gkp_rot_rows).sort_values("Pair_6GW_Pts", ascending=False).head(8).reset_index(drop=True)
        if gkp_rot_rows else pd.DataFrame()
    )

    def_rot_rows = []
    my_defs = [pid for pid in rosters[my_team] if p_pos[pid] == "DEF" and not is_protected(pid)]
    if my_defs:
        weak_def = min(my_defs, key=lambda pid: p_meta[pid]["ROS"])
        base6 = sim_xi_horizon(state, rosters[my_team], 6)
        other_defs = [pid for pid in rosters[my_team] if p_pos[pid] == "DEF" and pid != weak_def]
        for fid in top_fa_by_pos["DEF"]:
            g6 = sim_xi_horizon(state, (rosters[my_team] - {weak_def}) | {fid}, 6) - base6
            wks_top3 = sum(1 for w in range(6) if sum(1 for oid in other_defs if p_gw6[oid][w] > p_gw6[fid][w]) < 3)
            def_rot_rows.append({
                "Drop_DEF": f"{p_meta[weak_def]['Display_Name']} ({p_meta[weak_def]['status']})",
                "Add_Rot_DEF": f"{p_meta[fid]['Display_Name']} ({p_meta[fid]['Team']})",
                "6GW_XI_Gain": g6,
                "ROS_Delta": p_meta[fid]["ROS"] - p_meta[weak_def]["ROS"],
                "Weeks_Top3_DEF": wks_top3,
                "FA_Fix6": p_meta[fid]["Fix6"],
            })
    def_rot_df = (
        pd.DataFrame(def_rot_rows).sort_values("6GW_XI_Gain", ascending=False).head(8).reset_index(drop=True)
        if def_rot_rows else pd.DataFrame()
    )

    id_to_name = dict(zip(entries_df["id"], entries_df["entry_name"]))
    st_list = league_details.get("standings", [])
    if st_list and "rank" in st_list[0] and pd.to_numeric(pd.DataFrame(st_list)["rank"], errors="coerce").notna().all():
        st_df = pd.DataFrame(st_list).sort_values("rank", ascending=False)
        waiver_order = [id_to_name[le] for le in st_df["league_entry"] if le in id_to_name]
        order_src = "Reverse Live Standings"
    elif "waiver_pick" in entries_df.columns:
        waiver_order = entries_df.sort_values("waiver_pick")["entry_name"].tolist()
        order_src = "API waiver_pick"
    else:
        waiver_order, order_src = league_teams, "Alphabetical Fallback"

    my_pick_num = waiver_order.index(my_team) + 1 if my_team in waiver_order else len(waiver_order)
    n_rivals = max(1, len(waiver_order) - 1)

    ahead_targets: set = set()
    rival_demand: Dict[int, int] = {}
    radar_rows = []

    for idx, tm in enumerate(waiver_order):
        pick_num = idx + 1
        picks_ahead = pick_num < my_pick_num
        moves = my_waivers if tm == my_team else best_moves_for_team(tm, top_n=10)
        if not moves.empty:
            top_u = moves.drop_duplicates(subset=["Add_ID"]).head(3)
            if tm != my_team:
                for aid in top_u["Add_ID"].astype(int):
                    rival_demand[aid] = rival_demand.get(aid, 0) + 1
                if picks_ahead:
                    for aid in top_u["Add_ID"].head(2).astype(int):
                        ahead_targets.add(aid)
            t1 = top_u.iloc[0]
            t2 = top_u.iloc[1] if len(top_u) > 1 else None
            radar_rows.append({
                "Pick": f"#{pick_num}",
                "Manager": tm + (" (YOU)" if tm == my_team else (" [AHEAD]" if picks_ahead else "")),
                "Top_Target_1": f"{t1['Add_FA']} [{t1['Pos']}] (+{t1['4GW_XI_Gain']:.2f} XI)",
                "Likely_Drop_1": t1["Drop"],
                "Backup_Target_2": f"{t2['Add_FA']} [{t2['Pos']}] (+{t2['4GW_XI_Gain']:.2f} XI)" if t2 is not None else "-",
            })
        else:
            radar_rows.append({
                "Pick": f"#{pick_num}", "Manager": tm,
                "Top_Target_1": "None", "Likely_Drop_1": "-", "Backup_Target_2": "-",
            })

    priority_df = pd.DataFrame()
    if not my_waivers.empty:
        my_top_u = my_waivers.drop_duplicates(subset=["Add_ID"]).head(10).copy()

        def _classify(aid: int) -> str:
            aid = int(aid)
            dem = rival_demand.get(aid, 0)
            if aid in ahead_targets:
                return "SNIPE RISK (Rival Ahead)"
            if dem >= 2:
                return "CLAIM #1 (Won't Survive R2)"
            if dem == 1:
                return "MODERATE (1 Rival Wants)"
            return "ROUND-2 SAFE (0 Demand)"

        my_top_u["Rival_Demand"] = my_top_u["Add_ID"].map(lambda aid: f"{rival_demand.get(int(aid), 0)}/{n_rivals} rivals")
        my_top_u["Claim_Priority"] = my_top_u["Add_ID"].map(_classify)
        priority_df = my_top_u[[
            "Pos", "Add_FA", "Set_Pieces", "Drop", "Net_Score", "4GW_XI_Gain",
            "ROS_Delta", "GW1_XI_Gain", "Rival_Demand", "Claim_Priority",
        ]].reset_index(drop=True)

    return {
        "waivers_df": my_waivers.drop(columns=["Add_ID", "Drop_ID"]) if not my_waivers.empty else pd.DataFrame(),
        "priority_df": priority_df,
        "gkp_rot_df": gkp_rot_df,
        "def_rot_df": def_rot_df,
        "radar_df": pd.DataFrame(radar_rows),
        "waiver_order": waiver_order,
        "order_src": order_src,
        "my_pick_num": my_pick_num,
    }


def simulate_waiver_queue(
    state: Dict[str, Any],
    my_team: str,
    moves: List[Tuple[int, int]],
    n_sims: int = 3000,
) -> Dict[str, Any]:
    p_meta = state["p_meta"]
    base_roster = set(state["rosters"][my_team])
    gws_4 = state["gws_4"]

    if not moves:
        return {"valid": False, "error": "Add at least one Drop → Add move to simulate."}

    new_roster = set(base_roster)
    seen_drops, seen_adds = set(), set()
    ros_delta = 0.0
    step_rows = []
    running_4gw = sim_xi_horizon(state, new_roster, 4)

    for idx, (drop_id, add_id) in enumerate(moves, 1):
        drop_id, add_id = int(drop_id), int(add_id)
        if drop_id in seen_drops or add_id in seen_adds:
            return {"valid": False, "error": "Duplicate player selected across queued claims."}
        if drop_id not in new_roster:
            return {"valid": False, "error": f"{p_meta[drop_id]['web_name']} is not on your current roster."}
        if p_meta[drop_id]["Pos"] != p_meta[add_id]["Pos"]:
            return {
                "valid": False,
                "error": f"Claim #{idx} mismatch: cannot drop {p_meta[drop_id]['Pos']} ({p_meta[drop_id]['web_name']}) for {p_meta[add_id]['Pos']} ({p_meta[add_id]['web_name']}).",
            }
        seen_drops.add(drop_id)
        seen_adds.add(add_id)
        new_roster = (new_roster - {drop_id}) | {add_id}
        after_step = sim_xi_horizon(state, new_roster, 4)
        step_ros = p_meta[add_id]["ROS"] - p_meta[drop_id]["ROS"]
        ros_delta += step_ros
        step_rows.append({
            "Claim": f"#{idx}",
            "Pos": p_meta[drop_id]["Pos"],
            "Drop": p_meta[drop_id]["Display_Name"],
            "Add_FA": f"{p_meta[add_id]['Display_Name']} ({p_meta[add_id]['Team']})",
            "Incremental_4GW_XI": after_step - running_4gw,
            "ROS_Delta": step_ros,
        })
        running_4gw = after_step

    base_w = sim_xi_weekly_breakdown(state, base_roster, 4)
    new_w = sim_xi_weekly_breakdown(state, new_roster, 4)
    weekly_df = pd.DataFrame({
        "Gameweek": [f"GW {g}" for g in gws_4],
        "Before": base_w,
        "After": new_w,
        "Delta": [a - b for a, b in zip(new_w, base_w)],
    })

    mc_before = run_correlated_monte_carlo(state, my_team, n_sims=n_sims, rng_seed=42)
    mc_after = run_correlated_monte_carlo(state, my_team, n_sims=n_sims, rng_seed=42, custom_my_roster=new_roster)
    new_xi, _, new_form, new_gw1_pts = optimize_lineup(state, my_team, custom_roster_ids=new_roster)

    return {
        "valid": True,
        "total_4gw_delta": sum(new_w) - sum(base_w),
        "gw1_delta": new_w[0] - base_w[0],
        "ros_delta": ros_delta,
        "new_form": new_form,
        "new_gw1_pts": new_gw1_pts,
        "mc_mean_delta": mc_after["my_mean"] - mc_before["my_mean"],
        "mc_top_delta": mc_after["my_top_score_pct"] - mc_before["my_top_score_pct"],
        "mc_h2h_delta": (
            (mc_after["h2h_win_pct"] - mc_before["h2h_win_pct"])
            if (mc_after["is_h2h"] and mc_after["h2h_win_pct"] is not None and mc_before["h2h_win_pct"] is not None)
            else None
        ),
        "mc_floor_after": mc_after["my_floor"],
        "mc_ceil_after": mc_after["my_ceil"],
        "steps_df": pd.DataFrame(step_rows),
        "weekly_df": weekly_df,
        "new_xi_df": new_xi,
    }


# =============================================================================
# 4-GW STARTING-XI TRADE FINDER & CUSTOM TRADE SANDBOX
# =============================================================================
def run_trade_finder(
    state: Dict[str, Any],
    my_team: str,
    min_xi_gain: float = 0.75,
    min_vorp_gain: float = 0.00,
    min_rival_form: float = -0.25,
    healthy_only: bool = True,
    target_rival: str = "ALL",
) -> Dict[str, Any]:
    df = state["df"]
    rosters = state["rosters"]
    league_teams = state["league_teams"]
    base_4gw = {tm: sim_xi_horizon(state, rosters[tm], 4) for tm in league_teams}

    pool = df[df["Owner Name"] != "Free Agent"].copy()
    if healthy_only:
        pool = pool[pool["status"].isin(["a", "d"])].copy()

    my_p = pool[pool["Owner Name"] == my_team].to_dict("records")
    rivals = [t for t in league_teams if t != my_team]
    if target_rival != "ALL":
        rivals = [r for r in rivals if r == target_rival]

    sim1_rows = []
    for riv in rivals:
        riv_p = pool[pool["Owner Name"] == riv].to_dict("records")
        for m in my_p:
            for r in riv_p:
                if m["Pos"] != r["Pos"]:
                    continue
                v_gain = float(r["VORP"] - m["VORP"])
                f_gain = float(m["form"] - r["form"])
                if v_gain >= min_vorp_gain and f_gain >= min_rival_form:
                    new_my = (rosters[my_team] - {int(m["id"])}) | {int(r["id"])}
                    new_rv = (rosters[riv] - {int(r["id"])}) | {int(m["id"])}
                    my_xi_g = sim_xi_horizon(state, new_my, 4) - base_4gw[my_team]
                    rv_xi_g = sim_xi_horizon(state, new_rv, 4) - base_4gw[riv]
                    if my_xi_g >= min_xi_gain:
                        sim1_rows.append({
                            "Rival": riv,
                            "Pos": m["Pos"],
                            "You_Give": m["Display_Name"],
                            "You_Get": r["Display_Name"],
                            "Your_4GW_XI_Gain": my_xi_g,
                            "Rival_4GW_XI_Gain": rv_xi_g,
                            "ROS_Delta": float(r["ROS_Val"] - m["ROS_Val"]),
                            "Your_VORP_Gain": v_gain,
                            "Rival_Form_Gain": f_gain,
                            "Luck_Edge": float(m["Luck_Gap"] - r["Luck_Gap"]),
                        })

    sim2_rows = []
    my_pairs = [(a, b) for a, b in combinations(my_p, 2) if a["Pos"] != b["Pos"]]
    for riv in rivals:
        riv_p = pool[pool["Owner Name"] == riv].to_dict("records")
        riv_pairs = [(a, b) for a, b in combinations(riv_p, 2) if a["Pos"] != b["Pos"]]
        for m1, m2 in my_pairs:
            ma, mb = (m1, m2) if m1["Pos"] < m2["Pos"] else (m2, m1)
            m_key = (ma["Pos"], mb["Pos"])
            for r1, r2 in riv_pairs:
                ra, rb = (r1, r2) if r1["Pos"] < r2["Pos"] else (r2, r1)
                if (ra["Pos"], rb["Pos"]) != m_key:
                    continue
                v_gain = float((ra["VORP"] + rb["VORP"]) - (ma["VORP"] + mb["VORP"]))
                f_gain = float((ma["form"] + mb["form"]) - (ra["form"] + rb["form"]))
                give_take = (
                    (ra["VORP"] > ma["VORP"] + 0.10 and mb["form"] > rb["form"] + 0.25)
                    or (rb["VORP"] > mb["VORP"] + 0.10 and ma["form"] > ra["form"] + 0.25)
                )
                if v_gain >= min_vorp_gain and f_gain >= min_rival_form and give_take:
                    new_my = (rosters[my_team] - {int(ma["id"]), int(mb["id"])}) | {int(ra["id"]), int(rb["id"])}
                    new_rv = (rosters[riv] - {int(ra["id"]), int(rb["id"])}) | {int(ma["id"]), int(mb["id"])}
                    my_xi_g = sim_xi_horizon(state, new_my, 4) - base_4gw[my_team]
                    rv_xi_g = sim_xi_horizon(state, new_rv, 4) - base_4gw[riv]
                    if my_xi_g >= min_xi_gain:
                        sim2_rows.append({
                            "Rival": riv,
                            "Positions": f"{ma['Pos']}+{mb['Pos']}",
                            "You_Give": f"{ma['Display_Name']} + {mb['Display_Name']}",
                            "You_Get": f"{ra['Display_Name']} + {rb['Display_Name']}",
                            "Your_4GW_XI_Gain": my_xi_g,
                            "Rival_4GW_XI_Gain": rv_xi_g,
                            "ROS_Delta": float((ra["ROS_Val"] + rb["ROS_Val"]) - (ma["ROS_Val"] + mb["ROS_Val"])),
                            "Your_VORP_Gain": v_gain,
                            "Rival_Form_Gain": f_gain,
                            "Luck_Edge": float((ma["Luck_Gap"] + mb["Luck_Gap"]) - (ra["Luck_Gap"] + rb["Luck_Gap"])),
                        })

    t1_df = pd.DataFrame(sim1_rows).sort_values("Your_4GW_XI_Gain", ascending=False).reset_index(drop=True) if sim1_rows else pd.DataFrame()
    t2_df = pd.DataFrame(sim2_rows).sort_values("Your_4GW_XI_Gain", ascending=False).reset_index(drop=True) if sim2_rows else pd.DataFrame()
    win_win_df = t2_df[t2_df["Rival_4GW_XI_Gain"] > 0].reset_index(drop=True) if not t2_df.empty else pd.DataFrame()

    return {
        "base_4gw": base_4gw,
        "trades_1v1": t1_df,
        "trades_2v2": t2_df,
        "win_win": win_win_df,
    }


def evaluate_custom_trade(
    state: Dict[str, Any],
    my_team: str,
    rival_team: str,
    give_ids: List[int],
    get_ids: List[int],
) -> Dict[str, Any]:
    p_meta = state["p_meta"]
    rosters = state["rosters"]
    gws_4 = state["gws_4"]

    if not give_ids or not get_ids:
        return {"valid": False, "error": "Select at least one player on each side."}
    give_pos = sorted([p_meta[pid]["Pos"] for pid in give_ids])
    get_pos = sorted([p_meta[pid]["Pos"] for pid in get_ids])
    if give_pos != get_pos:
        return {
            "valid": False,
            "error": f"Illegal FPL Draft trade — positions must match exactly (Giving {give_pos} vs Getting {get_pos}).",
        }

    my_base_w = sim_xi_weekly_breakdown(state, rosters[my_team], 4)
    rv_base_w = sim_xi_weekly_breakdown(state, rosters[rival_team], 4)
    new_my = (rosters[my_team] - set(give_ids)) | set(get_ids)
    new_rv = (rosters[rival_team] - set(get_ids)) | set(give_ids)
    my_new_w = sim_xi_weekly_breakdown(state, new_my, 4)
    rv_new_w = sim_xi_weekly_breakdown(state, new_rv, 4)

    my_xi_delta = sum(my_new_w) - sum(my_base_w)
    rv_xi_delta = sum(rv_new_w) - sum(rv_base_w)
    ros_delta = sum(p_meta[i]["ROS"] for i in get_ids) - sum(p_meta[i]["ROS"] for i in give_ids)
    vorp_delta = sum(p_meta[i]["VORP"] for i in get_ids) - sum(p_meta[i]["VORP"] for i in give_ids)
    rival_form_delta = sum(p_meta[i]["form"] for i in give_ids) - sum(p_meta[i]["form"] for i in get_ids)

    weekly_df = pd.DataFrame({
        "Gameweek": [f"GW {g}" for g in gws_4],
        "Your_Before": my_base_w,
        "Your_After": my_new_w,
        "Your_Delta": [a - b for a, b in zip(my_new_w, my_base_w)],
        "Rival_Delta": [a - b for a, b in zip(rv_new_w, rv_base_w)],
    })

    if my_xi_delta > 0.5 and ros_delta >= -0.15:
        verdict = "STRONG ACCEPT (Upgrades both 4-GW XI & ROS)"
    elif my_xi_delta > 0.5 and ros_delta < -0.15:
        verdict = "SHORT-TERM WIN (Gains 4-GW XI, slight ROS dip)"
    elif my_xi_delta <= 0.5 and ros_delta > 0.25:
        verdict = "LONG-TERM STASH (Upgrades ROS, flat/down next 4 GWs)"
    else:
        verdict = "DECLINE (Net downgrade)"

    return {
        "valid": True,
        "my_xi_delta": my_xi_delta,
        "rv_xi_delta": rv_xi_delta,
        "ros_delta": ros_delta,
        "vorp_delta": vorp_delta,
        "rival_form_delta": rival_form_delta,
        "verdict": verdict,
        "weekly_df": weekly_df,
    }


# =============================================================================
# SEASON-LONG OVERRIDE ACCURACY TRACKER (CSV EXPORT / IMPORT & AUTO-GRADING)
# =============================================================================
def export_override_log_df(state: Dict[str, Any]) -> pd.DataFrame:
    next_gw = state["next_gw"]
    p_meta = state["p_meta"]
    rows = []
    for pid, ov in state.get("active_overrides", {}).items():
        meta = p_meta[pid]
        rows.append({
            "gw": int(next_gw),
            "player_id": int(pid),
            "web_name": meta["web_name"],
            "Pos": meta["Pos"],
            "Team": meta["Team"],
            "raw_gw1_proj": round(float(meta["Raw_GW1_Proj"]), 3),
            "override_gw1_proj": round(float(meta["GW1_Proj"]), 3),
            "xmins_override": ov["xmins"] if ov["xmins"] is not None else "",
            "eye_adj_pct": round(float(ov["eye_adj_pct"]), 1),
            "apply_to_horizon": bool(ov.get("apply_to_horizon", True)),
            "note": ov.get("note", ""),
        })
    return pd.DataFrame(rows)


def grade_override_history(state: Dict[str, Any], log_df: pd.DataFrame) -> Dict[str, Any]:
    required = {"gw", "player_id", "raw_gw1_proj", "override_gw1_proj"}
    if log_df is None or log_df.empty or not required.issubset(set(log_df.columns)):
        return {"graded_df": pd.DataFrame(), "summary": None, "pending_count": 0}

    hist_cache = state.get("hist_cache", {})
    graded_rows = []
    pending_count = 0

    for _, r in log_df.iterrows():
        gw = int(pd.to_numeric(r["gw"], errors="coerce") or 0)
        pid = int(pd.to_numeric(r["player_id"], errors="coerce") or 0)
        raw_p = float(pd.to_numeric(r["raw_gw1_proj"], errors="coerce") or 0.0)
        ov_p = float(pd.to_numeric(r["override_gw1_proj"], errors="coerce") or 0.0)

        hist = hist_cache.get(pid, [])
        matches_in_gw = [m for m in hist if int(m.get("round", -1) or -1) == gw]
        if not matches_in_gw:
            pending_count += 1
            continue

        actual_pts = float(sum(float(m.get("total_points", 0) or 0) for m in matches_in_gw))
        raw_abs = abs(actual_pts - raw_p)
        ov_abs = abs(actual_pts - ov_p)
        graded_rows.append({
            "GW": gw,
            "Player": str(r.get("web_name", f"ID {pid}")),
            "Pos": str(r.get("Pos", "")),
            "Raw_Proj": raw_p,
            "Your_Override": ov_p,
            "Actual_Pts": actual_pts,
            "Raw_Abs_Err": raw_abs,
            "Your_Abs_Err": ov_abs,
            "Your_Edge": raw_abs - ov_abs,
            "Note": str(r.get("note", "")),
        })

    if not graded_rows:
        return {"graded_df": pd.DataFrame(), "summary": None, "pending_count": pending_count}

    gdf = pd.DataFrame(graded_rows).sort_values(["GW", "Player"], ascending=[False, True]).reset_index(drop=True)
    raw_rmse = float(np.sqrt(np.mean((gdf["Actual_Pts"] - gdf["Raw_Proj"]) ** 2)))
    ov_rmse = float(np.sqrt(np.mean((gdf["Actual_Pts"] - gdf["Your_Override"]) ** 2)))
    raw_mae = float(gdf["Raw_Abs_Err"].mean())
    ov_mae = float(gdf["Your_Abs_Err"].mean())
    win_rate = float(np.mean(gdf["Your_Edge"] > 0) * 100.0)

    return {
        "graded_df": gdf,
        "pending_count": pending_count,
        "summary": {
            "n_graded": len(gdf),
            "raw_rmse": raw_rmse,
            "your_rmse": ov_rmse,
            "rmse_alpha": raw_rmse - ov_rmse,
            "raw_mae": raw_mae,
            "your_mae": ov_mae,
            "win_rate_pct": win_rate,
        },
    }


# =============================================================================
# WEEKLY DEADLINE EXECUTIVE BRIEF & POWER RANKINGS
# =============================================================================
def build_weekly_action_plan(
    state: Dict[str, Any],
    my_team: str,
    waiver_res: Dict[str, Any],
    trade_res: Dict[str, Any],
) -> Dict[str, Any]:
    df = state["df"]
    my_sq = df[df["Owner Name"] == my_team]
    flagged = my_sq[my_sq["status"] != "a"][["Display_Name", "Pos", "Team", "status", "Return_Info", "news"]].copy()

    top_waiver = None
    if not waiver_res["priority_df"].empty:
        r0 = waiver_res["priority_df"].iloc[0]
        top_waiver = (
            f"**Add {r0['Add_FA']}** (Drop {r0['Drop']}) · "
            f"`+{r0['4GW_XI_Gain']:.2f}` 4-GW XI · `{r0['ROS_Delta']:+.2f}` ROS · *{r0['Claim_Priority']}*"
        )

    top_trade = None
    if not trade_res["win_win"].empty:
        t0 = trade_res["win_win"].iloc[0]
        top_trade = (
            f"**Win-Win vs. {t0['Rival']}:** Give `{t0['You_Give']}` → Get `{t0['You_Get']}` · "
            f"`+{t0['Your_4GW_XI_Gain']:.2f}` Your XI / `+{t0['Rival_4GW_XI_Gain']:.2f}` Rival XI"
        )
    elif not trade_res["trades_2v2"].empty:
        t0 = trade_res["trades_2v2"].iloc[0]
        top_trade = (
            f"**Top 2v2 vs. {t0['Rival']}:** Give `{t0['You_Give']}` → Get `{t0['You_Get']}` · "
            f"`+{t0['Your_4GW_XI_Gain']:.2f}` Your XI (`{t0['Rival_Form_Gain']:+.1f}` Rival Form)"
        )

    pen_fas = df[
        (df["Owner Name"] == "Free Agent")
        & (df["status"] == "a")
        & (df["Set_Pieces"].str.contains("PEN#1", na=False))
        & (df["Proj_4GW"] >= 9.0)
    ].sort_values("Proj_4GW", ascending=False)[["Display_Name", "Pos", "Team", "Set_Pieces", "Proj_4GW", "ROS_Val"]].head(5)

    return {
        "flagged_df": flagged.reset_index(drop=True),
        "top_waiver": top_waiver,
        "top_trade": top_trade,
        "pen_fas_df": pen_fas.reset_index(drop=True),
    }


def compute_power_rankings(state: Dict[str, Any]) -> pd.DataFrame:
    df = state["df"]
    rosters = state["rosters"]
    next_gw = state["next_gw"]
    rows = []
    for tm in state["league_teams"]:
        sub = df[df["Owner Name"] == tm]
        _, _, form_str, gw1_pts = optimize_lineup(state, tm)
        xi_4gw = sim_xi_horizon(state, rosters[tm], 4)
        rows.append({
            "Team": tm,
            f"GW{next_gw}_Best_XI": gw1_pts,
            "Proj_4GW_XI": xi_4gw,
            "Avg_Per_GW": xi_4gw / 4.0,
            "GKP_VORP": float(sub[sub["Pos"] == "GKP"]["VORP"].mean()),
            "DEF_VORP": float(sub[sub["Pos"] == "DEF"]["VORP"].mean()),
            "MID_VORP": float(sub[sub["Pos"] == "MID"]["VORP"].mean()),
            "FWD_VORP": float(sub[sub["Pos"] == "FWD"]["VORP"].mean()),
            "Total_VORP": float(sub["VORP"].sum()),
            "Formation": form_str,
        })
    return pd.DataFrame(rows).sort_values("Proj_4GW_XI", ascending=False).reset_index(drop=True)
