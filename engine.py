"""
FPL Draft Analytics Engine (v2.6 Production Backend)
----------------------------------------------------
Unified 50/50 Ensemble (V1 Calibrated + V2.5 Component Ridge) with:
  - Permanent `code`-based Classic/Draft ID sync
  - Zero-lookahead Home/Away team xG & xGC ratings
  - Optional live bookmaker Odds API anchor for GW1 (automatic xG fallback)
  - Exact 1x discrete Poisson GKP save & GC penalty math (2026/27 rules)
  - Intelligent Injury & Suspension Return-Date Parsing + Fitness Ramp-Up (GW1-GW6)
  - Trailing-DNP stripping for returning injured/suspended players
  - Automated FPL Context: Set-Piece roles (#1 PEN/COR/FK), Prior-Season history_past, Price consensus
  - Human-in-the-loop Eye-Test, xMins & Return-GW Override Engine (propagates to all tabs)
  - Glass-Box Point-by-Point Component Breakdown
  - 6-GW Split Fixture Ticker (Attack vs. Defense)
  - Multi-Move Waiver Queue Simulator + Best 2-Move Combo Finder
  - Correlated Match-Level Monte Carlo Simulator (Classic & H2H auto-detect)
  - Automated Weekly Action Plan & Recommendations Engine
"""

from __future__ import annotations

import copy
import re
from concurrent.futures import ThreadPoolExecutor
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
ENGINE_VERSION = "2.6"

GOAL_PTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_ORDER = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
VALID_FORMATIONS = [
    (3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2),
    (4, 5, 1), (5, 2, 3), (5, 3, 2), (5, 4, 1),
]
# Calibrated positional single-match residual SDs (from out-of-sample backtest)
POS_STD = {"GKP": 2.65, "DEF": 2.73, "MID": 2.94, "FWD": 3.38}

# Bayesian per-90 priors for V2.5 component model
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
# Fallback parameters if called very early in a season (< 6 GWs completed)
DEFAULT_V1_PARAMS = [0.690, 0.123, 0.450, 0.015, 0.052, 0.918]

K_SV = np.arange(0, 22)
K_GC = np.arange(0, 15)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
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
# INTELLIGENT INJURY & SUSPENSION RETURN-DATE PARSER (GW1-GW6 RAMP-UP)
# =============================================================================
def parse_return_date(news: str, ref_date: pd.Timestamp) -> Tuple[Optional[pd.Timestamp], str]:
    """
    Parse official FPL `news` strings like:
      - 'Hamstring injury - Expected back 02 Jan'
      - 'Suspended until 28 Dec'
      - 'Calf injury - Expected back mid Jan'
      - 'Knee injury - Unknown return date'
    Returns (parsed_timestamp_or_None, kind) where kind in {'exact', 'fuzzy', 'unknown', 'long_term', 'none'}.
    """
    txt = str(news or "").strip()
    if not txt:
        return None, "none"
    low = txt.lower()

    if any(k in low for k in ("loan", "left the club", "joined ", "transferred to", "season-ending", "out for the season", "rest of the season")):
        return None, "long_term"
    if "unknown return date" in low or "unknown" in low:
        return None, "unknown"

    def _resolve_year(month: int, day: int) -> Optional[pd.Timestamp]:
        day = min(day, 28 if month == 2 else (30 if month in (4, 6, 9, 11) else 31))
        try:
            dt = pd.Timestamp(year=ref_date.year, month=month, day=day, tz="UTC")
        except Exception:
            return None
        if (dt - ref_date).days < -120:
            dt = pd.Timestamp(year=ref_date.year + 1, month=month, day=day, tz="UTC")
        elif (dt - ref_date).days > 240:
            dt = pd.Timestamp(year=ref_date.year - 1, month=month, day=day, tz="UTC")
        return dt

    m1 = re.search(
        r"(?:expected back|suspended until|until|back|return(?:ing)?)\s+(\d{1,2})\s+([a-z]{3,9})",
        low,
    )
    if m1:
        day_i = int(m1.group(1))
        mon_i = MONTH_MAP.get(m1.group(2))
        if mon_i:
            return _resolve_year(mon_i, day_i), "exact"

    m2 = re.search(
        r"(?:expected back|suspended until|until|back|return(?:ing)?)\s+([a-z]{3,9})\s+(\d{1,2})",
        low,
    )
    if m2:
        mon_i = MONTH_MAP.get(m2.group(1))
        day_i = int(m2.group(2))
        if mon_i:
            return _resolve_year(mon_i, day_i), "exact"

    m3 = re.search(r"(early|mid|late|end of)\s+([a-z]{3,9})", low)
    if m3:
        mon_i = MONTH_MAP.get(m3.group(2))
        if mon_i:
            day_i = {"early": 5, "mid": 15, "late": 25, "end of": 27}[m3.group(1)]
            return _resolve_year(mon_i, day_i), "fuzzy"

    m4 = re.search(r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", low)
    if m4:
        mon_i = MONTH_MAP.get(m4.group(2))
        if mon_i:
            return _resolve_year(mon_i, int(m4.group(1))), "exact"

    return None, "none"


def compute_injury_schedule(
    status: str,
    play_prob_gw1: float,
    news: str,
    gws_6: List[int],
    gw_dates: List[pd.Timestamp],
    r5_mins: float,
    ref_date: pd.Timestamp,
    override_return_gw: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes week-by-week availability probability `p_weeks[0..5]` and fitness minutes
    ramp-up multiplier `ramp_weeks[0..5]` across the next 6 gameweeks.
    """
    next_gw = gws_6[0]

    if override_return_gw is not None and int(override_return_gw) > 0:
        rgw = int(override_return_gw)
        if rgw >= 99 or rgw > gws_6[-1]:
            return {
                "p_weeks": [0.0] * 6,
                "ramp_weeks": [0.0] * 6,
                "return_gw": None if rgw >= 99 else rgw,
                "return_date": None,
                "return_label": "Out 6+ GWs ✎" if rgw >= 99 else f"GW {rgw} ✎",
            }
        p_w, r_w = [], []
        long_layoff = (status == "i") and (r5_mins < 90)
        for g in gws_6:
            if g < rgw:
                p_w.append(0.0)
                r_w.append(0.0)
            elif g == rgw:
                if status == "s":
                    p_w.append(1.0)
                    r_w.append(1.0)
                elif g == next_gw and status == "a":
                    p_w.append(1.0)
                    r_w.append(1.0)
                else:
                    p_w.append(0.85 if long_layoff else 0.92)
                    r_w.append(0.82 if long_layoff else 0.92)
            elif g == rgw + 1:
                p_w.append(0.96 if long_layoff else 1.0)
                r_w.append(0.95 if long_layoff else 1.0)
            else:
                p_w.append(1.0)
                r_w.append(1.0)
        return {
            "p_weeks": p_w,
            "ramp_weeks": r_w,
            "return_gw": rgw,
            "return_date": None,
            "return_label": f"GW {rgw} ✎",
        }

    if status == "a":
        return {
            "p_weeks": [1.0] * 6,
            "ramp_weeks": [1.0] * 6,
            "return_gw": next_gw,
            "return_date": None,
            "return_label": "Fit",
        }

    if status == "u":
        return {
            "p_weeks": [0.0] * 6,
            "ramp_weeks": [0.0] * 6,
            "return_gw": None,
            "return_date": None,
            "return_label": "Unavailable",
        }

    ret_dt, kind = parse_return_date(news, ref_date)

    if status == "d":
        p0 = play_prob_gw1 if play_prob_gw1 > 0.0 else 0.50
        p1 = 0.98 if p0 >= 0.75 else 0.90
        r0 = 0.94 if p0 >= 0.75 else 0.88
        r1 = 0.98 if p0 >= 0.75 else 0.95
        lbl = f"GW {next_gw} ({int(round(p0 * 100))}%)"
        return {
            "p_weeks": [p0, p1, 1.0, 1.0, 1.0, 1.0],
            "ramp_weeks": [r0, r1, 1.0, 1.0, 1.0, 1.0],
            "return_gw": next_gw,
            "return_date": ret_dt,
            "return_label": lbl,
        }

    if status == "s":
        if ret_dt is not None:
            p_w, r_w, first_gw = [], [], None
            for w, g in enumerate(gws_6):
                if gw_dates[w] >= ret_dt - pd.Timedelta(hours=12):
                    p_w.append(1.0)
                    r_w.append(1.0)
                    if first_gw is None:
                        first_gw = g
                else:
                    p_w.append(0.0)
                    r_w.append(0.0)
            lbl = f"GW {first_gw} ({ret_dt.strftime('%d %b')})" if first_gw else f"After {ret_dt.strftime('%d %b')}"
            return {
                "p_weeks": p_w,
                "ramp_weeks": r_w,
                "return_gw": first_gw,
                "return_date": ret_dt,
                "return_label": lbl,
            }
        return {
            "p_weeks": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "ramp_weeks": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "return_gw": gws_6[1],
            "return_date": None,
            "return_label": f"Est. GW {gws_6[1]} (Susp)",
        }

    if kind == "long_term":
        return {
            "p_weeks": [0.0] * 6,
            "ramp_weeks": [0.0] * 6,
            "return_gw": None,
            "return_date": None,
            "return_label": "Long-Term Out",
        }

    if ret_dt is not None:
        p_w, r_w, first_gw = [], [], None
        long_layoff = r5_mins < 90
        for w, g in enumerate(gws_6):
            days_after = (gw_dates[w] - ret_dt).total_seconds() / 86400.0
            if days_after < -1.0:
                if w == 0 and play_prob_gw1 > 0.0:
                    p_w.append(play_prob_gw1)
                    r_w.append(0.85)
                    if first_gw is None:
                        first_gw = g
                else:
                    p_w.append(0.0)
                    r_w.append(0.0)
            elif days_after <= 6.0:
                p_w.append(0.78 if long_layoff else 0.88)
                r_w.append(0.80 if long_layoff else 0.90)
                if first_gw is None:
                    first_gw = g
            elif days_after <= 13.0:
                p_w.append(0.94 if long_layoff else 0.98)
                r_w.append(0.94 if long_layoff else 0.98)
                if first_gw is None:
                    first_gw = g
            else:
                p_w.append(1.0)
                r_w.append(1.0)
                if first_gw is None:
                    first_gw = g
        dt_tag = ret_dt.strftime("%d %b")
        lbl = f"Est. GW {first_gw} ({dt_tag})" if first_gw else f"After GW {gws_6[-1]} ({dt_tag})"
        return {
            "p_weeks": p_w,
            "ramp_weeks": r_w,
            "return_gw": first_gw,
            "return_date": ret_dt,
            "return_label": lbl,
        }

    if kind == "unknown":
        return {
            "p_weeks": [play_prob_gw1, 0.12, 0.25, 0.40, 0.55, 0.65],
            "ramp_weeks": [0.80 if play_prob_gw1 > 0 else 0.0, 0.82, 0.85, 0.88, 0.90, 0.92],
            "return_gw": None,
            "return_date": None,
            "return_label": "Unknown Return",
        }

    return {
        "p_weeks": [play_prob_gw1, 0.45, 0.78, 0.92, 0.96, 1.0],
        "ramp_weeks": [0.85 if play_prob_gw1 > 0 else 0.0, 0.85, 0.92, 0.96, 1.0, 1.0],
        "return_gw": gws_6[2],
        "return_date": None,
        "return_label": f"Est. GW {gws_6[1]}-{gws_6[2]}",
    }


def build_set_piece_badge(row: pd.Series) -> Tuple[str, bool]:
    """Returns readable set-piece badge (e.g. '#1 PEN, #1 COR') and whether player is #1 penalty taker."""
    badges = []
    is_pen1 = False
    pen = pd.to_numeric(row.get("penalties_order"), errors="coerce")
    cor = pd.to_numeric(row.get("corners_and_indirect_freekicks_order"), errors="coerce")
    dfk = pd.to_numeric(row.get("direct_freekicks_order"), errors="coerce")

    if pd.notna(pen) and int(pen) == 1:
        badges.append("#1 PEN")
        is_pen1 = True
    elif pd.notna(pen) and int(pen) == 2:
        badges.append("#2 PEN")
    if pd.notna(cor) and int(cor) == 1:
        badges.append("#1 COR")
    if pd.notna(dfk) and int(dfk) == 1:
        badges.append("#1 FK")

    return ", ".join(badges), is_pen1


def compute_past_season_baseline(past_hist: List[Dict[str, Any]]) -> Tuple[float, int]:
    """Extract weighted prior-season points per 90 (last 2 seasons with >=450 mins) from history_past."""
    if not past_hist:
        return 0.0, 0
    recent = past_hist[-2:]
    num, den, tot_mins = 0.0, 0.0, 0
    for idx, s in enumerate(recent):
        mins = int(s.get("minutes", 0) or 0)
        pts = float(s.get("total_points", 0) or 0)
        if mins >= 450:
            w = 1.0 if idx == len(recent) - 1 else 0.55
            p90 = pts / (mins / 90.0)
            num += w * p90
            den += w
            tot_mins += mins
    return (num / den if den > 0 else 0.0), tot_mins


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
    """Pull live EPL 1X2 + Totals odds from The Odds API (automatic xG fallback if blank/error)."""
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
    """Aggregate match-by-match team xG & xGC from player histories (with fixtures fallback)."""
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
        gh, ga = float(r.get("team_h_score", 0) or 0), float(r.get("team_a_score", 0) or 0)
        rows.append({"gw": gw, "team": th, "was_home": True, "att_raw": gh, "def_raw": ga})
        rows.append({"gw": gw, "team": ta, "was_home": False, "att_raw": ga, "def_raw": gh})
    return pd.DataFrame(rows)


def compute_xg_ratings_before_gw(
    tm_df: pd.DataFrame, team_ids: List[int], max_gw_exclusive: int, prior: float = 6.0
) -> Tuple[Dict[int, Dict[str, float]], float, float]:
    """Strict zero-lookahead home/away attack & defense ratings using only gw < max_gw_exclusive."""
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
    """Compute (att_mult, def_mult, lam_gf, lam_gc, opp_def_weak, opp_att_str)."""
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


def _compute_player_state_from_hist(
    hist: List[Dict[str, Any]],
    pos: str,
    strip_trailing_dnps: bool = False,
) -> Dict[str, float]:
    """
    Extract probabilistic minutes, Bayesian per-90 rates, DefCon hit-rate, and V1 features.
    When `strip_trailing_dnps=True` (used for injured/suspended players' WHEN-FIT baseline),
    trailing consecutive 0-minute injury absences are removed so returning stars are not
    diluted by matches missed on the physio table.
    """
    pr = POS_PRIORS_25[pos]
    dc_thresh = 10 if pos == "DEF" else 12

    use_hist = list(hist)
    trailing_dnps = 0
    if strip_trailing_dnps and use_hist:
        while use_hist and int(use_hist[-1].get("minutes", 0) or 0) == 0:
            use_hist.pop()
            trailing_dnps += 1

    n = len(use_hist)
    if n == 0:
        return {
            "n_matches": 0, "tot_mins": 0.0, "r5_mins": 0.0, "trailing_dnps": trailing_dnps,
            "p_60": 0.0, "p_sub": 0.0, "avg_m60": 85.0, "avg_msub": 22.0, "xmins_90": 0.0,
            "xg90": pr["xg"], "xa90": pr["xa"], "sv90": pr["sv"],
            "bon90": pr["bon"], "crd90": pr["crd"], "dc_hr": pr["dc_hr"],
            "s_xpts": 0.0, "r5_xpts": 0.0, "ppg": 0.0, "frm": 0.0,
        }

    mins_arr = np.array([int(m.get("minutes", 0) or 0) for m in use_hist], dtype=float)
    pts_arr = np.array([float(m.get("total_points", 0) or 0) for m in use_hist], dtype=float)
    xg_arr = np.array([float(m.get("expected_goals", 0) or 0) for m in use_hist], dtype=float)
    xa_arr = np.array([float(m.get("expected_assists", 0) or 0) for m in use_hist], dtype=float)
    dc_arr = np.array([float(m.get("defensive_contribution", 0) or 0) for m in use_hist], dtype=float)
    sv_arr = np.array([float(m.get("saves", 0) or 0) for m in use_hist], dtype=float)
    bon_arr = np.array([float(m.get("bonus", 0) or 0) for m in use_hist], dtype=float)
    crd_arr = np.array(
        [int(m.get("yellow_cards", 0) or 0) + 3 * int(m.get("red_cards", 0) or 0) for m in use_hist],
        dtype=float,
    )
    v1_x_arr = np.array([match_xpts_exact(m, pos) for m in use_hist], dtype=float)

    rec_m = mins_arr[max(0, n - 8):]
    dec_w = 0.78 ** np.arange(len(rec_m) - 1, -1, -1)
    dec_w /= dec_w.sum()

    p_60 = 0.97 * (0.70 * float(np.sum(dec_w * (rec_m >= 60))) + 0.30 * float
