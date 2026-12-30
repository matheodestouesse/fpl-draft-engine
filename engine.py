"""
FPL Draft Analytics Engine (v3.3 Production Backend — Per-Position Waiver Rankings + Online Buzz, Live Odds & Positional Ridge)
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
import unicodedata
import xml.etree.ElementTree as ET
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
ENGINE_VERSION = "3.3"
DECAY_4GW_WEIGHTS = (0.45, 0.25, 0.18, 0.12)
FLAT_4GW_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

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
    "GKP": {"xg": 0.00, "xa": 0.01, "dc_hr": 0.00, "dc90": 0.0, "sv": 3.0, "bon": 0.25, "crd": 0.06},
    "DEF": {"xg": 0.06, "xa": 0.07, "dc_hr": 0.25, "dc90": 8.2, "sv": 0.0, "bon": 0.22, "crd": 0.16},
    "MID": {"xg": 0.16, "xa": 0.14, "dc_hr": 0.14, "dc90": 7.4, "sv": 0.0, "bon": 0.28, "crd": 0.15},
    "FWD": {"xg": 0.34, "xa": 0.11, "dc_hr": 0.02, "dc90": 4.2, "sv": 0.0, "bon": 0.38, "crd": 0.13},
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
        # If parsed date is >120 days before ref_date, it refers to next calendar year (e.g. Dec -> Jan)
        if (dt - ref_date).days < -120:
            dt = pd.Timestamp(year=ref_date.year + 1, month=month, day=day, tz="UTC")
        # If parsed date is >240 days in the future, it may be from prior year
        elif (dt - ref_date).days > 240:
            dt = pd.Timestamp(year=ref_date.year - 1, month=month, day=day, tz="UTC")
        return dt

    # Pattern 1: "02 Jan", "28 Dec", "15 Feb"
    m1 = re.search(
        r"(?:expected back|suspended until|until|back|return(?:ing)?)\s+(\d{1,2})\s+([a-z]{3,9})",
        low,
    )
    if m1:
        day_i = int(m1.group(1))
        mon_i = MONTH_MAP.get(m1.group(2))
        if mon_i:
            return _resolve_year(mon_i, day_i), "exact"

    # Pattern 2: "Jan 02", "Dec 28"
    m2 = re.search(
        r"(?:expected back|suspended until|until|back|return(?:ing)?)\s+([a-z]{3,9})\s+(\d{1,2})",
        low,
    )
    if m2:
        mon_i = MONTH_MAP.get(m2.group(1))
        day_i = int(m2.group(2))
        if mon_i:
            return _resolve_year(mon_i, day_i), "exact"

    # Pattern 3: "early Jan", "mid Feb", "late Dec", "end of Jan"
    m3 = re.search(r"(early|mid|late|end of)\s+([a-z]{3,9})", low)
    if m3:
        mon_i = MONTH_MAP.get(m3.group(2))
        if mon_i:
            day_i = {"early": 5, "mid": 15, "late": 25, "end of": 27}[m3.group(1)]
            return _resolve_year(mon_i, day_i), "fuzzy"

    # Pattern 4: bare "02 Jan" anywhere in news
    m4 = re.search(r"(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", low)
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

    # 1. Manual User Override for Return GW takes absolute priority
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

    # 2. Automatic status + news date intelligence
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
        # Default 1-match suspension when no date is specified
        return {
            "p_weeks": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "ramp_weeks": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "return_gw": gws_6[1],
            "return_date": None,
            "return_label": f"Est. GW {gws_6[1]} (Susp)",
        }

    # status == "i" (Injured)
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
                # First match back — realistic fitness ramp-up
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
        # Gradual uncertainty ramp when FPL has no return date yet (users can override Return_GW)
        return {
            "p_weeks": [play_prob_gw1, 0.12, 0.25, 0.40, 0.55, 0.65],
            "ramp_weeks": [0.80 if play_prob_gw1 > 0 else 0.0, 0.82, 0.85, 0.88, 0.90, 0.92],
            "return_gw": None,
            "return_date": None,
            "return_label": "Unknown Return",
        }

    # Generic injured without explicit "unknown" (short knock)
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
) -> Tuple[Dict[Tuple[int, int], Tuple[float, float]], pd.DataFrame, str, Dict[Tuple[int, int], str]]:
    """Pull live EPL 1X2 + Totals odds from The Odds API (automatic xG fallback if blank/error)."""
    if not odds_api_key or not str(odds_api_key).strip():
        return {}, pd.DataFrame(), "Off (using zero-lookahead xG/xGC ratings)", {}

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
            return {}, pd.DataFrame(), f"Odds API error ({resp.status_code}) — fell back to xG ratings", {}
        events = resp.json()
        rem_credits = resp.headers.get("x-requests-remaining", "?")
    except Exception as exc:
        return {}, pd.DataFrame(), f"Odds API unreachable ({type(exc).__name__}) — fell back to xG ratings", {}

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
    event_map: Dict[Tuple[int, int], str] = {}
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
            if ev.get("id"):
                event_map[(hid, aid)] = str(ev["id"])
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
        return {}, pd.DataFrame(), f"No GW {next_gw} matches found in Odds API yet (credits left: {rem_credits})", {}

    status = f"Active ({len(market_lambdas)}/{len(gw1_pairs)} GW {next_gw} matches anchored | credits left: {rem_credits})"
    return market_lambdas, pd.DataFrame(rows), status, event_map


def _norm_player_name(name: str) -> str:
    txt = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    txt = re.sub(r"[^a-z0-9\s]", " ", txt.lower()).strip()
    return re.sub(r"\s+", " ", txt)


def fetch_anytime_goalscorer_odds(
    odds_api_key: Optional[str],
    event_map: Dict[Tuple[int, int], str],
    players_df: pd.DataFrame,
    session: requests.Session,
) -> Tuple[Dict[int, float], Optional[str]]:
    """
    Pulls live GW1 Anytime Goalscorer props via The Odds API event-odds endpoint
    (1 credit per match using regions=us; ~10 credits per full GW refresh).
    Converts vig-adjusted decimal odds to Poisson expected goals per player.
    """
    if not odds_api_key or not str(odds_api_key).strip() or not event_map:
        return {}, None

    # Pre-index player lookup per team_id for zero-collision matching
    team_players: Dict[int, List[Tuple[int, str, str, str]]] = {}
    for _, r in players_df.iterrows():
        pid = int(r["id"])
        tid = int(r["team"])
        full = _norm_player_name(f"{r.get('first_name', '')} {r.get('second_name', '')}")
        web = _norm_player_name(r.get("web_name", ""))
        sec = _norm_player_name(r.get("second_name", ""))
        team_players.setdefault(tid, []).append((pid, full, web, sec))

    def _match_player(raw_name: str, hid: int, aid: int) -> Optional[int]:
        q = _norm_player_name(raw_name)
        if not q:
            return None
        q_tokens = q.split()
        cands = team_players.get(hid, []) + team_players.get(aid, [])
        # 1. Exact full name or web_name match
        for pid, full, web, sec in cands:
            if q == full or q == web:
                return pid
        # 2. First-initial + last-name or last-name token match (unique within the 2 clubs)
        last_q = q_tokens[-1]
        matches = []
        for pid, full, web, sec in cands:
            sec_tokens = sec.split()
            web_tokens = web.split()
            if last_q in sec_tokens or last_q in web_tokens:
                if len(q_tokens) >= 2 and full:
                    if full.split()[0][:1] == q_tokens[0][:1]:
                        matches.append(pid)
                else:
                    matches.append(pid)
        if len(matches) == 1:
            return matches[0]
        return None

    def _fetch_event(item: Tuple[Tuple[int, int], str]):
        (hid, aid), ev_id = item
        url = f"https://api.the-odds-api.com/v4/sports/soccer_epl/events/{ev_id}/odds"
        params = {
            "apiKey": str(odds_api_key).strip(),
            "regions": "us",
            "markets": "player_goal_scorer_anytime",
            "oddsFormat": "decimal",
        }
        try:
            resp = session.get(url, params=params, timeout=10)
            if resp.status_code != 200:
                return {}, None
            js = resp.json()
            rem = resp.headers.get("x-requests-remaining")
            price_lists: Dict[str, List[float]] = {}
            for bm in js.get("bookmakers", []):
                for mkt in bm.get("markets", []):
                    if mkt.get("key") != "player_goal_scorer_anytime":
                        continue
                    for o in mkt.get("outcomes", []):
                        nm = o.get("description") or o.get("name") or ""
                        pr = float(o.get("price", 0) or 0)
                        if nm and pr > 1.01:
                            price_lists.setdefault(str(nm), []).append(pr)
            out: Dict[int, float] = {}
            for raw_nm, prices in price_lists.items():
                pid = _match_player(raw_nm, hid, aid)
                if pid is not None:
                    avg_dec = float(np.mean(prices))
                    # Remove ~8% anytime-scorer overround, then invert Poisson P(G>=1) = 1 - exp(-lam)
                    p_any = float(np.clip((1.0 / avg_dec) / 1.08, 0.01, 0.85))
                    lam_g = float(-np.log(1.0 - p_any))
                    out[pid] = lam_g
            return out, rem
        except Exception:
            return {}, None

    player_mkt_xg: Dict[int, float] = {}
    last_rem: Optional[str] = None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res_map, rem in ex.map(_fetch_event, list(event_map.items())):
            player_mkt_xg.update(res_map)
            if rem is not None:
                last_rem = rem

    return player_mkt_xg, last_rem

# =============================================================================
# LIVE ONLINE NEWS & COMMUNITY BUZZ ENGINE (RSS + REDDIT)
# =============================================================================
BUZZ_RSS_FEEDS = [
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/rss.xml"),
    ("Sky Sports", "https://www.skysports.com/rss/12040"),
    ("The Guardian", "https://www.theguardian.com/football/premierleague/rss"),
]
BUZZ_REDDIT_FEEDS = [
    ("r/FantasyPL", "https://www.reddit.com/r/FantasyPL/hot.json?limit=35"),
    ("r/DraftEPL", "https://www.reddit.com/r/DraftEPL/hot.json?limit=25"),
]

BUZZ_STRONG_NEG = (
    "ruled out", "out for", "hamstring", "acl", "surgery", "fracture",
    "torn ", "sidelined", "setback", "suspended", "red card", "banned",
    "long-term injury", "scans reveal", "misses ", "miss the",
)
BUZZ_MOD_NEG = (
    "doubt", "doubtful", "knock", "minor injury", "assessed", "touch and go",
    "benched", "dropped", "rotated", "rested", "subbed off", "limped off",
    "fatigue", "avoid", "sell ", "drop ", "injured", "injury", "concern",
)
BUZZ_STRONG_POS = (
    "back in training", "fully fit", "ready to start", "available",
    "cleared to play", "on penalties", "penalty taker", "nailed",
    "essential", "must buy", "must own", "returns to training",
)
BUZZ_MOD_POS = (
    "returning", "recovery", "boost", "in form", "haul", "hat-trick",
    "brace", "impressive", "bargain", "differential", "waiver",
    "pick up", "pickup", "target", "buy ", "start ", "clinical", "shines",
)

# Short/ambiguous surnames that need full-name or team-name co-occurrence in general news
AMBIGUOUS_SURNAMES = {
    "white", "wood", "king", "rice", "cash", "young", "long", "ward",
    "cook", "hill", "hall", "cole", "rose", "gray", "grey", "green",
    "brown", "smith", "jones", "james", "henry", "lewis", "scott",
    "davis", "clark", "stone", "cross", "burns", "small", "rich",
    "son", "silva", "gomez", "martin", "taylor", "thomas", "wilson",
}


def _score_headline_sentiment(text: str) -> Tuple[float, bool]:
    """Returns (sentiment_score in [-1, 1], has_risk_flag) using FPL-tuned lexicon."""
    low = f" {str(text or '').lower()} "
    score = 0.0
    risk_flag = False
    for kw in BUZZ_STRONG_NEG:
        if kw in low:
            score -= 0.90
            risk_flag = True
    for kw in BUZZ_MOD_NEG:
        if kw in low:
            score -= 0.42
            if kw in ("doubt", "doubtful", "knock", "benched", "dropped", "injured", "injury", "limped off"):
                risk_flag = True
    for kw in BUZZ_STRONG_POS:
        if kw in low:
            score += 0.75
    for kw in BUZZ_MOD_POS:
        if kw in low:
            score += 0.35
    return float(np.clip(score, -1.0, 1.0)), risk_flag


def fetch_online_buzz_signals(
    players_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    session: requests.Session,
    enable_buzz: bool = True,
    mock_items: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], pd.DataFrame, str]:
    """
    Scrapes live Premier League news (BBC, Sky, Guardian RSS) + Reddit (r/FantasyPL, r/DraftEPL)
    and maps headlines/posts to players with bounded sentiment & risk flags.
    Gracefully falls back if any feed times out or rate-limits.
    """
    if not enable_buzz:
        return {}, pd.DataFrame(), "Off"

    items: List[Dict[str, Any]] = []
    sources_ok = 0

    if mock_items is not None:
        items = list(mock_items)
        sources_ok = 1
    else:
        def _fetch_rss(pair: Tuple[str, str]) -> Tuple[bool, List[Dict[str, Any]]]:
            src_name, url = pair
            out: List[Dict[str, Any]] = []
            try:
                resp = session.get(url, timeout=8)
                if resp.status_code != 200:
                    return False, []
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item")[:35]:
                    title = (item.findtext("title") or "").strip()
                    desc = (item.findtext("description") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    if title:
                        out.append({
                            "source": src_name,
                            "title": title,
                            "text": f"{title} {desc[:220]}",
                            "link": link,
                            "weight": 1.25,
                            "is_fpl_sub": False,
                        })
                return True, out
            except Exception:
                return False, []

        def _fetch_reddit(pair: Tuple[str, str]) -> Tuple[bool, List[Dict[str, Any]]]:
            src_name, url = pair
            out: List[Dict[str, Any]] = []
            try:
                hdrs = {"User-Agent": "Mozilla/5.0 (compatible; FPLDraftEngine/3.2; +https://streamlit.io)"}
                resp = session.get(url, headers=hdrs, timeout=8)
                if resp.status_code != 200:
                    return False, []
                children = resp.json().get("data", {}).get("children", [])
                for ch in children:
                    d = ch.get("data", {})
                    title = str(d.get("title", "") or "").strip()
                    ups = int(d.get("ups", 1) or 1)
                    permalink = str(d.get("permalink", "") or "")
                    if not title or d.get("stickied"):
                        continue
                    # Log-scale Reddit upvotes so viral posts count more without dominating
                    w = float(np.clip(0.65 + 0.18 * np.log1p(max(0, ups)), 0.65, 1.80))
                    out.append({
                        "source": src_name,
                        "title": title,
                        "text": title,
                        "link": f"https://www.reddit.com{permalink}" if permalink else "",
                        "weight": w,
                        "is_fpl_sub": True,
                    })
                return True, out
            except Exception:
                return False, []

        with ThreadPoolExecutor(max_workers=5) as ex:
            rss_res = list(ex.map(_fetch_rss, BUZZ_RSS_FEEDS))
            red_res = list(ex.map(_fetch_reddit, BUZZ_REDDIT_FEEDS))

        for ok, arr in rss_res + red_res:
            if ok:
                sources_ok += 1
            items.extend(arr)

    if not items:
        return {}, pd.DataFrame(), "Unavailable (feeds timed out — using xG + Odds)"

    id_to_team_name = teams_df.set_index("id")["name"].astype(str).str.lower().to_dict()
    id_to_short = teams_df.set_index("id")["short_name"].astype(str).str.lower().to_dict()

    # Index relevant players (rostered, active minutes, or notable price)
    cand_mask = (
        (players_df["Owner Name"] != "Free Agent")
        | (players_df["minutes"] >= 90)
        | (players_df["Price"] >= 5.0)
    )
    cand_df = players_df[cand_mask]

    player_patterns: List[Tuple[int, str, str, str, str, re.Pattern, Optional[re.Pattern]]] = []
    for _, r in cand_df.iterrows():
        pid = int(r["id"])
        tid = int(r["team"])
        web = str(r.get("web_name", "") or "").strip()
        full = f"{r.get('first_name', '')} {r.get('second_name', '')}".strip()
        web_n = _norm_player_name(web)
        full_n = _norm_player_name(full)
        t_name = id_to_team_name.get(tid, "")
        t_short = id_to_short.get(tid, "")
        if len(web_n) < 3:
            continue
        p_full = re.compile(r"\b" + re.escape(full_n) + r"\b") if len(full_n) >= 5 else None
        p_web = re.compile(r"\b" + re.escape(web_n) + r"\b")
        player_patterns.append((pid, web, web_n, t_name, t_short, p_web, p_full))

    buzz_acc: Dict[int, Dict[str, Any]] = {}
    feed_rows: List[Dict[str, Any]] = []

    for it in items:
        norm_txt = _norm_player_name(it["text"])
        if not norm_txt:
            continue
        sent, has_risk = _score_headline_sentiment(it["text"])
        w = float(it.get("weight", 1.0))
        is_fpl_sub = bool(it.get("is_fpl_sub", False))
        matched_names: List[str] = []

        for pid, web, web_n, t_name, t_short, p_web, p_full in player_patterns:
            matched = False
            if p_full is not None and p_full.search(norm_txt):
                matched = True
            elif p_web.search(norm_txt):
                if web_n in AMBIGUOUS_SURNAMES and not is_fpl_sub:
                    # Require club name co-occurrence for common words in general sports news
                    if (t_name and t_name in norm_txt) or (t_short and re.search(r"\b" + re.escape(t_short) + r"\b", norm_txt)):
                        matched = True
                else:
                    matched = True

            if matched:
                matched_names.append(web)
                rec = buzz_acc.setdefault(pid, {
                    "mentions": 0,
                    "w_sum": 0.0,
                    "score_sum": 0.0,
                    "risk_hits": 0,
                    "headlines": [],
                })
                rec["mentions"] += 1
                rec["w_sum"] += w
                rec["score_sum"] += sent * w
                if has_risk:
                    rec["risk_hits"] += 1
                if len(rec["headlines"]) < 3:
                    rec["headlines"].append(f"[{it['source']}] {it['title']}")

        if matched_names:
            feed_rows.append({
                "Source": it["source"],
                "Players": ", ".join(dict.fromkeys(matched_names))[:60],
                "Headline": it["title"],
                "Sentiment": round(sent, 2),
                "Signal": "⚠️ Risk" if has_risk else ("🔥 Positive" if sent >= 0.25 else "📰 Neutral"),
                "Link": it.get("link", ""),
            })

    buzz_map: Dict[int, Dict[str, Any]] = {}
    for pid, rec in buzz_acc.items():
        avg_sent = rec["score_sum"] / max(1e-6, rec["w_sum"])
        # Slight volume boost for multi-mention positive buzz (capped at 1.0)
        vol_factor = min(1.0, 0.65 + 0.175 * rec["mentions"])
        net_score = float(np.clip(avg_sent * vol_factor, -1.0, 1.0))
        if rec["risk_hits"] > 0 and net_score <= -0.15:
            tag = "⚠️ Risk / News"
        elif net_score >= 0.20:
            tag = "🔥 Trending Up"
        elif net_score <= -0.20:
            tag = "❄️ Cooling Off"
        else:
            tag = "📰 In News"

        buzz_map[pid] = {
            "mentions": int(rec["mentions"]),
            "score": net_score,
            "risk_hits": int(rec["risk_hits"]),
            "tag": tag,
            "headlines": rec["headlines"],
        }

    feed_df = pd.DataFrame(feed_rows)
    status = f"Active ({len(items)} items, {len(buzz_map)} players matched)"
    return buzz_map, feed_df, status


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
    tm_df: pd.DataFrame,
    team_ids: List[int],
    max_gw_exclusive: int,
    prior: float = 5.0,
    half_life_gws: float = 7.0,
) -> Tuple[Dict[int, Dict[str, float]], float, float]:
    """Strict zero-lookahead exponentially decayed home/away attack & defense ratings (gw < max_gw_exclusive)."""
    sub = tm_df[tm_df["gw"] < max_gw_exclusive].copy() if not tm_df.empty else pd.DataFrame()
    if sub.empty:
        return (
            {int(tid): {"att_h": 1.0, "att_a": 1.0, "def_h": 1.0, "def_a": 1.0} for tid in team_ids},
            1.45,
            1.15,
        )
    ref_gw = float(sub["gw"].max())
    sub["_w"] = np.power(0.5, np.maximum(0.0, ref_gw - sub["gw"].astype(float)) / max(1.0, half_life_gws))

    h_sub = sub[sub["was_home"] == True]
    a_sub = sub[sub["was_home"] == False]

    def _wmean(df_part: pd.DataFrame, col: str, default: float) -> float:
        if df_part.empty:
            return default
        w_sum = float(df_part["_w"].sum())
        return float((df_part[col] * df_part["_w"]).sum() / w_sum) if w_sum > 1e-6 else default

    lg_h_xg = _wmean(h_sub, "att_raw", 1.45)
    lg_a_xg = _wmean(a_sub, "att_raw", 1.15)
    lg_h_ga = _wmean(h_sub, "def_raw", 1.15)
    lg_a_ga = _wmean(a_sub, "def_raw", 1.45)

    ratings: Dict[int, Dict[str, float]] = {}
    for tid in team_ids:
        hg = h_sub[h_sub["team"] == tid]
        ag = a_sub[a_sub["team"] == tid]
        hw = float(hg["_w"].sum())
        aw = float(ag["_w"].sum())
        att_h = (float((hg["att_raw"] * hg["_w"]).sum()) + prior * lg_h_xg) / (hw + prior)
        att_a = (float((ag["att_raw"] * ag["_w"]).sum()) + prior * lg_a_xg) / (aw + prior)
        def_h = (float((hg["def_raw"] * hg["_w"]).sum()) + prior * lg_h_ga) / (hw + prior)
        def_a = (float((ag["def_raw"] * ag["_w"]).sum()) + prior * lg_a_ga) / (aw + prior)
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
            "bon90": pr["bon"], "crd90": pr["crd"], "dc_hr": pr["dc_hr"], "dc90": pr["dc90"],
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
    dc90 = shrunk_rate_25(dc_arr.sum(), tot_m, dc_arr[r5_s:].sum(), r5_m, pr["dc90"], 270.0) if pos != "GKP" else 0.0

    # If stripping DNPs for a returning player, also avoid diluting s_xpts by earlier injury gaps
    played_mask = mins_arr > 0
    if strip_trailing_dnps and np.any(played_mask):
        s_xpts_val = float(np.mean(v1_x_arr[played_mask]))
        ppg_val = float(np.mean(pts_arr[played_mask]))
        r5_played = v1_x_arr[played_mask][-5:]
        frm_played = pts_arr[played_mask][-5:]
        r5_xpts_val = float(np.mean(r5_played))
        frm_val = float(np.mean(frm_played))
    else:
        s_xpts_val = float(np.mean(v1_x_arr))
        ppg_val = float(np.mean(pts_arr))
        r5_xpts_val = float(np.mean(v1_x_arr[r5_s:]))
        frm_val = float(np.mean(pts_arr[r5_s:]))

    return {
        "n_matches": n,
        "tot_mins": tot_m,
        "r5_mins": r5_m,
        "trailing_dnps": trailing_dnps,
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
        "dc90": dc90,
        "s_xpts": s_xpts_val,
        "r5_xpts": r5_xpts_val,
        "ppg": ppg_val,
        "frm": frm_val,
    }


def _match_components(
    st: Dict[str, float],
    pos: str,
    was_home: bool,
    att_mult: float,
    def_mult: float,
    lam_gc: float,
) -> Dict[str, float]:
    """Compute exact 2026/27 component expected points for a single fixture."""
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
    if pos != "GKP":
        lam_dc = max(0.0, st.get("dc90", POS_PRIORS_25[pos]["dc90"]) * (avg_m60 / 90.0) * (def_mult ** 0.35))
        p_dc_pois = float(poisson.sf(9 if pos == "DEF" else 11, lam_dc))
        c_dc = p_60 * 2.0 * float(np.clip(0.65 * p_dc_pois + 0.35 * st["dc_hr"], 0.0, 0.95))
    else:
        c_dc = 0.0
    c_bon = xmins_90 * st["bon90"] * (0.5 + 0.5 * (att_mult if pos in ("MID", "FWD") else (1.0 / def_mult)))
    c_crd = -xmins_90 * st["crd90"]

    return {
        "c_app": c_app, "c_goal": c_goal, "c_ast": c_ast,
        "c_cs": c_cs, "c_gc": c_gc, "c_sv": c_sv,
        "c_dc": c_dc, "c_bon": c_bon, "c_crd": c_crd,
        "is_home": float(int(was_home)),
    }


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


def _state_with_custom_xmins(base_st: Dict[str, float], target_xmins: float) -> Tuple[Dict[str, float], float]:
    """
    Translates a user's manual Expected Minutes (0-90) into coherent probabilistic
    p_60, p_sub, avg_m60, xmins_90, and V1 minutes-scaling factor.
    """
    st = dict(base_st)
    xm = float(np.clip(target_xmins, 0.0, 90.0))
    orig_xm90 = max(0.30, float(base_st.get("xmins_90", 0.75)))

    if xm <= 0.5:
        st["p_60"] = 0.0
        st["p_sub"] = 0.0
        st["avg_m60"] = 85.0
        st["xmins_90"] = 0.0
        return st, 0.0

    if xm < 60.0:
        p60 = float(np.clip((xm - 35.0) / 45.0, 0.0, 0.45))
        psub = float(np.clip((xm / 45.0) - p60, 0.15, 0.95 - p60))
        st["p_60"] = p60
        st["p_sub"] = psub
        st["avg_m60"] = 68.0
        st["xmins_90"] = xm / 90.0
    else:
        p60 = float(np.clip(0.65 + 0.33 * ((xm - 60.0) / 30.0), 0.65, 0.98))
        psub = float(max(0.0, (0.98 - p60) * 0.45))
        st["p_60"] = p60
        st["p_sub"] = psub
        st["avg_m60"] = max(62.0, xm)
        st["xmins_90"] = xm / 90.0

    v1_scale = float(np.clip(st["xmins_90"] / orig_xm90, 0.0, 1.45))
    return st, v1_scale


def fit_and_backtest_ensemble(
    hist_cache: Dict[int, List[Dict[str, Any]]],
    pid_to_team: Dict[int, int],
    pid_to_pos: Dict[int, str],
    tm_df: pd.DataFrame,
    team_ids: List[int],
) -> Dict[str, Any]:
    """Strict zero-lookahead walk-forward backtest + full-season production fit."""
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
                "dc90": shrunk_rate_25(dc_arr[:i].sum(), tot_m, dc_arr[r5_s:i].sum(), r5_m, pr["dc90"], 270.0) if pos != "GKP" else 0.0,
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

    def _fit_pos_ridge(train_df: pd.DataFrame) -> Dict[str, Any]:
        global_m = RidgeCV(alphas=np.logspace(0.5, 3.5, 25)).fit(train_df[RIDGE_FEATS].values, train_df["actual"].values)
        models: Dict[str, Any] = {"GLOBAL": global_m}
        for pos_k in ("GKP", "DEF", "MID", "FWD"):
            sub_p = train_df[train_df["Pos"] == pos_k]
            if len(sub_p) >= 40:
                models[pos_k] = RidgeCV(alphas=np.logspace(0.5, 3.5, 25)).fit(sub_p[RIDGE_FEATS].values, sub_p["actual"].values)
            else:
                models[pos_k] = global_m
        return models

    def _predict_pos_ridge(models: Dict[str, Any], eval_df: pd.DataFrame) -> np.ndarray:
        preds = np.zeros(len(eval_df), dtype=float)
        for pos_k in ("GKP", "DEF", "MID", "FWD"):
            mask = (eval_df["Pos"] == pos_k).values
            if np.any(mask):
                m = models.get(pos_k, models["GLOBAL"])
                preds[mask] = np.maximum(0.0, m.predict(eval_df.loc[mask, RIDGE_FEATS].values))
        return preds

    v1_tr_p = _fit_v1(tr)
    ridge_tr_models = _fit_pos_ridge(tr)

    p_naive_te = te["frm"].values
    p_v1_te = _v1_predict_vec(te, v1_tr_p)
    p_r25_te = _predict_pos_ridge(ridge_tr_models, te)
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
    ridge_live = _fit_pos_ridge(bt_df)

    v1_params_df = pd.DataFrame({
        "Parameter": ["Intercept (b0)", "Season_xPts", "Roll5_xPts", "Season_PPG", "Recent_Form", "Fixture_Damping (k_fix)"],
        "Train_Fit": v1_tr_p,
        "Full_Season_Live": v1_live_p,
    })
    coef_dict: Dict[str, Any] = {"Feature": ["Intercept"] + RIDGE_FEATS}
    for pos_k in ("GKP", "DEF", "MID", "FWD"):
        m = ridge_live[pos_k]
        coef_dict[pos_k] = [float(m.intercept_)] + [float(c) for c in m.coef_]
    ridge_coefs_df = pd.DataFrame(coef_dict)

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
# PROJECTION COMPILER (SHARED BY INITIAL BUILD & LIVE USER OVERRIDES)
# =============================================================================
def _predict_single_fixture(
    st: Dict[str, float],
    pos: str,
    fix: Dict[str, Any],
    v1_p: List[float],
    ridge_model: Any,
    v1_min_scale: float = 1.0,
    is_pen1_small_sample: bool = False,
    mkt_goal_xg: Optional[float] = None,
    mkt_goal_weight: float = 0.0,
) -> Tuple[float, float, float, Dict[str, float]]:
    """
    Returns (ensemble_pts_when_fit, v1_pts, v25_pts, comp_dict) for one fixture.
    """
    b0, ws, wr, wp, wf, kf = v1_p
    r5_eff = st["r5_xpts"] if st["r5_mins"] >= 90 else st["s_xpts"]
    v1_fe = _v1_fix_edge(pos, fix["opp_def_weak"], fix["opp_att_str"])
    v1_base = b0 + ws * st["s_xpts"] + wr * r5_eff + wp * st["ppg"] + wf * st["frm"]
    p_v1 = max(0.0, v1_base * float(np.clip(1.0 + kf * v1_fe, 0.65, 1.35)) * v1_min_scale)

    comp = _match_components(
        st, pos, fix["was_home"], fix["att_mult"], fix["def_mult"], fix["lam_gc"]
    )
    if mkt_goal_xg is not None and mkt_goal_weight > 0.0 and pos != "GKP":
        w_g = float(np.clip(mkt_goal_weight, 0.0, 0.65))
        orig_c_goal = comp["c_goal"]
        mkt_c_goal = float(mkt_goal_xg) * GOAL_PTS[pos]
        comp["c_goal"] = (1.0 - w_g) * orig_c_goal + w_g * mkt_c_goal
        p_v1 = max(0.0, p_v1 + 0.50 * (comp["c_goal"] - orig_c_goal))
    if ridge_model is not None:
        m_pos = ridge_model.get(pos, ridge_model.get("GLOBAL")) if isinstance(ridge_model, dict) else ridge_model
        x_vec = np.array([comp[f] for f in RIDGE_FEATS], dtype=float)
        p_r25 = max(0.0, float(m_pos.intercept_ + np.dot(m_pos.coef_, x_vec)))
    else:
        p_r25 = max(0.0, sum(comp[f] for f in RIDGE_FEATS if f != "is_home"))

    # Light structural penalty-taker bump ONLY when small sample hasn't priced pens into xG yet
    pen_bump = 0.12 if is_pen1_small_sample else 0.0
    ens = 0.50 * p_v1 + 0.50 * p_r25 + pen_bump
    return ens, p_v1, p_r25, comp


def _compile_projections(
    base_state: Dict[str, Any],
    overrides: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Fast projection compiler (<0.05s) that turns pre-fetched player states + fixtures +
    optional user overrides into the complete unified engine state dict.
    """
    overrides = overrides or {}
    df = base_state["_raw_df"].copy()
    v1_p = base_state["_v1_p"]
    ridge_model = base_state["_ridge_model"]
    team_gw_fixtures = base_state["_team_gw_fixtures"]
    player_states_curr = base_state["_player_states_curr"]
    player_states_fit = base_state["_player_states_fit"]
    player_past_ppg = base_state["_player_past_ppg"]
    player_price_prior = base_state["_player_price_prior"]
    player_mkt_xg = base_state.get("_player_mkt_xg", {})
    mkt_goal_w = 0.55 * float(base_state.get("_market_weight", 0.75))
    buzz_map = base_state.get("buzz_map", {})
    buzz_weight = float(np.clip(base_state.get("_buzz_weight", 0.06), 0.0, 0.15))
    gws_6 = base_state["gws_6"]
    gw_median_dates = base_state["_gw_median_dates"]
    ref_date = base_state["_ref_date"]
    next_gw = base_state["next_gw"]
    kf = v1_p[5]

    p_gw6: Dict[int, List[float]] = {}
    p_gw6_avail: Dict[int, List[float]] = {}
    p_gw1_if_plays: Dict[int, float] = {}
    p_gw1_fixtures: Dict[int, List[Dict[str, Any]]] = {}
    p_gw1_breakdown: Dict[int, Dict[str, Any]] = {}
    p_play_prob: Dict[int, float] = {}
    p_pos: Dict[int, str] = {}
    p_meta: Dict[int, Dict[str, Any]] = {}

    cols_out: Dict[str, List[Any]] = {
        "Season_xPts": [], "Roll5_xPts": [], "Roll5_Mins": [], "Past_PPG": [],
        "ROS_Val": [], "P60_Prob": [], "Exp_Mins_GW1": [], "Fix1_Mult": [],
        "Fix4_Mult": [], "Fix6_Mult": [], "GW1_Proj": [], "Proj_4GW": [],
        "Proj_6GW": [], "Luck_Gap": [], "Return_GW": [], "Return_Est": [],
        "Override_Tag": [], "Eye_Test_%": [],
        "Buzz_Tag": [], "Buzz_Score": [], "Buzz_Mentions": [], "Buzz_Nudge_%": [], "Buzz_Headline": [],
    }

    for _, row in df.iterrows():
        pid = int(row["id"])
        pos = str(row["Pos"])
        tid = int(row["team"])
        status = str(row["status"])
        news = str(row.get("news", "") or "")
        sp_badge = str(row.get("Set_Pieces", "") or "")
        is_pen1 = bool(row.get("_is_pen1", False))
        raw_p1 = float(row["Play_Prob"])

        st_curr = player_states_curr[pid]
        st_fit = player_states_fit[pid]
        past_ppg = float(player_past_ppg.get(pid, 0.0))
        price_pr = float(player_price_prior.get(pid, 2.5))

        ov = overrides.get(pid, {})
        ov_xmins = ov.get("xmins")
        ov_ret_gw = ov.get("return_gw")
        ov_eye_pct = float(np.clip(ov.get("eye_pct", 0.0) or 0.0, -15.0, 15.0))
        ov_note = str(ov.get("note", "") or "").strip()
        b_info = buzz_map.get(pid, {})
        b_score = float(b_info.get("score", 0.0))
        b_mentions = int(b_info.get("mentions", 0))
        b_risk = int(b_info.get("risk_hits", 0))
        b_tag = str(b_info.get("tag", ""))
        b_heads = b_info.get("headlines", [])
        # Bounded online buzz multiplier (extra caution up to -10% if an otherwise 'Fit' player has a breaking risk headline)
        if buzz_weight > 0.0 and b_mentions > 0:
            raw_nudge = b_score * buzz_weight
            if status == "a" and b_risk > 0 and b_score < -0.25:
                raw_nudge = min(raw_nudge, -min(0.10, buzz_weight * 1.4))
            buzz_mult = float(np.clip(1.0 + raw_nudge, 0.85, 1.15))
        else:
            buzz_mult = 1.0
        buzz_nudge_pct = (buzz_mult - 1.0) * 100.0

        eye_mult = (1.0 + (ov_eye_pct / 100.0)) * buzz_mult
        has_override = (ov_xmins is not None) or (ov_ret_gw is not None and int(ov_ret_gw) > 0) or (abs(ov_eye_pct) > 1e-6)

        # Team-specific fixture kickoff dates for GW1..GW6 (fallback to GW median)
        gw_dates = []
        for w_idx, g in enumerate(gws_6):
            fl = team_gw_fixtures.get((tid, g), [])
            if fl and fl[0].get("kickoff_dt") is not None:
                gw_dates.append(fl[0]["kickoff_dt"])
            else:
                gw_dates.append(gw_median_dates[w_idx])

        # Intelligent week-by-week injury & suspension return schedule
        inj = compute_injury_schedule(
            status=status,
            play_prob_gw1=raw_p1,
            news=news,
            gws_6=gws_6,
            gw_dates=gw_dates,
            r5_mins=st_curr["r5_mins"],
            ref_date=ref_date,
            override_return_gw=ov_ret_gw,
        )
        p_weeks = list(inj["p_weeks"])
        ramp_weeks = list(inj["ramp_weeks"])

        # For players with <180 mins this season but strong prior-season history_past, allow returning stash projection
        tot_mins = float(row["minutes"])
        sample_ok = (tot_mins >= 180) or (st_curr["r5_mins"] >= 150) or (past_ppg >= 3.2 and status in ("i", "d", "s", "a"))

        # Choose healthy-when-fit state for ROS & returning GWs
        use_fit_state = st_fit if (status in ("i", "s", "d") and st_fit["tot_mins"] >= 180) else st_curr

        # Blend prior-season baseline for low-minute players (<600 mins) + light 10% Price consensus into ROS
        r5_fit_eff = use_fit_state["r5_xpts"] if use_fit_state["r5_mins"] >= 90 else use_fit_state["s_xpts"]
        curr_ros = (0.70 * use_fit_state["s_xpts"] + 0.30 * r5_fit_eff) if (tot_mins >= 180 or st_curr["r5_mins"] >= 150) else 0.0

        if past_ppg > 0.0 and tot_mins < 600:
            w_past = 0.35 * (1.0 - min(1.0, tot_mins / 600.0))
            if curr_ros <= 0.0:
                blended_ros = 0.78 * past_ppg
            else:
                blended_ros = (1.0 - w_past) * curr_ros + w_past * (0.85 * past_ppg)
        else:
            blended_ros = curr_ros

        if sample_ok and blended_ros > 0.0:
            ros_val = (0.90 * blended_ros + 0.10 * price_pr) * eye_mult
        else:
            ros_val = 0.0

        # If a player has 0 mins this season but good past_ppg and is returning, create a fallback fit state
        if use_fit_state["tot_mins"] < 180 and past_ppg >= 3.2:
            use_fit_state = dict(use_fit_state)
            use_fit_state["s_xpts"] = 0.80 * past_ppg
            use_fit_state["r5_xpts"] = 0.80 * past_ppg
            use_fit_state["ppg"] = 0.80 * past_ppg
            use_fit_state["frm"] = 0.80 * past_ppg
            use_fit_state["p_60"] = 0.78
            use_fit_state["p_sub"] = 0.12
            use_fit_state["xmins_90"] = 0.76

        # Apply manual GW1 xMins override if provided
        gw1_st_base = st_curr if status == "a" else use_fit_state
        gw1_v1_scale = 1.0
        if ov_xmins is not None:
            gw1_st_base, gw1_v1_scale = _state_with_custom_xmins(use_fit_state, float(ov_xmins))
            p_weeks[0] = 0.0 if float(ov_xmins) <= 0.5 else 1.0
            ramp_weeks[0] = 1.0

        is_pen1_small = is_pen1 and (tot_mins < 450)

        gw_pts_vec: List[float] = []
        gw_fix_mults: List[float] = []
        gw1_if_plays_val = 0.0
        gw1_v1_sum = 0.0
        gw1_v25_sum = 0.0
        gw1_comp_sum = {k: 0.0 for k in RIDGE_FEATS}

        for w_idx, g in enumerate(gws_6):
            fix_list = team_gw_fixtures.get((tid, g), [])
            if not fix_list:
                gw_pts_vec.append(0.0)
                gw_fix_mults.append(0.0)
                continue

            w_pts_healthy = 0.0
            w_mult_sum = 0.0
            w_st = gw1_st_base if w_idx == 0 else use_fit_state
            w_v1_sc = gw1_v1_scale if w_idx == 0 else 1.0

            # Apply fitness ramp-up + short-turnaround fixture congestion fatigue (outfielders only, skipped if xMins overridden)
            ramp = ramp_weeks[w_idx]
            min_rest = min((float(fx.get("rest_days", 7.0)) for fx in fix_list), default=7.0)
            fatigue_mult = 1.0
            if pos != "GKP" and min_rest <= 3.5 and not (w_idx == 0 and ov_xmins is not None):
                fatigue_mult = 0.94 if st_curr["r5_mins"] >= 360 else 0.97

            eff_mult = ramp * fatigue_mult
            if 0.0 < eff_mult < 0.999:
                w_st_eff = dict(w_st)
                w_st_eff["p_60"] = w_st["p_60"] * eff_mult
                w_st_eff["xmins_90"] = w_st["xmins_90"] * eff_mult
                w_v1_sc = w_v1_sc * (0.20 + 0.80 * eff_mult)
            else:
                w_st_eff = w_st

            for fx in fix_list:
                f_fe = _v1_fix_edge(pos, fx["opp_def_weak"], fx["opp_att_str"])
                w_mult_sum += float(np.clip(1.0 + kf * f_fe, 0.65, 1.35))
                if sample_ok:
                    p_mkt_g = player_mkt_xg.get(pid) if (w_idx == 0 and len(fix_list) == 1) else None
                    pts_fx, v1_fx, v25_fx, comp_fx = _predict_single_fixture(
                        w_st_eff, pos, fx, v1_p, ridge_model, w_v1_sc, is_pen1_small,
                        mkt_goal_xg=p_mkt_g, mkt_goal_weight=mkt_goal_w if p_mkt_g is not None else 0.0,
                    )
                    w_pts_healthy += pts_fx * eye_mult
                    if w_idx == 0:
                        gw1_v1_sum += v1_fx * eye_mult
                        gw1_v25_sum += v25_fx * eye_mult
                        for ck in RIDGE_FEATS:
                            gw1_comp_sum[ck] += comp_fx[ck] * (eye_mult if ck != "is_home" else 1.0)

            gw_fix_mults.append(w_mult_sum)
            if w_idx == 0:
                gw1_if_plays_val = w_pts_healthy
            gw_pts_vec.append(w_pts_healthy * p_weeks[w_idx])

        fix1_m = gw_fix_mults[0]
        fix4_m = float(np.mean(gw_fix_mults[:4]))
        fix6_m = float(np.mean(gw_fix_mults))
        proj4 = float(sum(gw_pts_vec[:4]))
        proj6 = float(sum(gw_pts_vec))

        exp_mins_gw1 = float(np.clip(gw1_st_base["xmins_90"] * 90.0 * p_weeks[0] * ramp_weeks[0], 0.0, 90.0))

        # Luck gap: actual 30-day form minus blended underlying xPts
        r5_conf = min(1.0, st_curr["r5_mins"] / 270.0)
        base_xpts = (0.45 * r5_conf * st_curr["r5_xpts"]) + ((1.0 - 0.45 * r5_conf) * st_curr["s_xpts"])
        luck_gap = (float(row["form"]) - base_xpts) if (status == "a" and sample_ok) else 0.0

        p_gw6[pid] = gw_pts_vec
        p_gw6_avail[pid] = p_weeks
        p_gw1_if_plays[pid] = gw1_if_plays_val
        p_gw1_fixtures[pid] = team_gw_fixtures.get((tid, next_gw), [])
        p_play_prob[pid] = p_weeks[0]
        p_pos[pid] = pos

        p_gw1_breakdown[pid] = {
            "App": gw1_comp_sum["c_app"] * p_weeks[0],
            "Goals": gw1_comp_sum["c_goal"] * p_weeks[0],
            "Assists": gw1_comp_sum["c_ast"] * p_weeks[0],
            "Clean_Sheet": gw1_comp_sum["c_cs"] * p_weeks[0],
            "GC_Pen": gw1_comp_sum["c_gc"] * p_weeks[0],
            "Saves": gw1_comp_sum["c_sv"] * p_weeks[0],
            "DefCon": gw1_comp_sum["c_dc"] * p_weeks[0],
            "Bonus": gw1_comp_sum["c_bon"] * p_weeks[0],
            "Cards": gw1_comp_sum["c_crd"] * p_weeks[0],
            "V1_GW1": gw1_v1_sum * p_weeks[0],
            "V25_GW1": gw1_v25_sum * p_weeks[0],
            "Ensemble_GW1": gw_pts_vec[0],
            "Weekly_6GW": gw_pts_vec,
            "Weekly_Avail": p_weeks,
            "Exp_Mins_GW1": exp_mins_gw1,
            "Return_Est": inj["return_label"],
            "Return_GW": inj["return_gw"],
            "News": news,
            "Set_Pieces": sp_badge,
            "Price": float(row.get("Price", 0.0)),
            "Past_PPG": past_ppg,
            "Override_Active": has_override,
            "Eye_Test_%": ov_eye_pct,
            "Note": ov_note,
        }

        p_meta[pid] = {
            "id": pid,
            "web_name": str(row["web_name"]),
            "display_name": str(row["web_name"]) + (" ✎" if has_override else ""),
            "Pos": pos,
            "Team": str(row["Team"]),
            "team_id": tid,
            "status": status,
            "Owner": str(row["Owner Name"]),
            "Draft_Status": str(row.get("Draft_Status", "a")),
            "Is_Locked": bool(row.get("Is_Locked", False)),
            "Season_xPts": use_fit_state["s_xpts"],
            "Roll5_xPts": st_curr["r5_xpts"],
            "ROS": ros_val,
            "p_60": gw1_st_base["p_60"],
            "Exp_Mins_GW1": exp_mins_gw1,
            "Fix1": fix1_m,
            "Fix4": fix4_m,
            "Fix6": fix6_m,
            "GW1_Proj": gw_pts_vec[0],
            "Proj_4GW": proj4,
            "Proj_6GW": proj6,
            "form": float(row["form"]),
            "ppg": float(row["points_per_game"]),
            "Luck_Gap": luck_gap,
            "Set_Pieces": sp_badge,
            "News": news,
            "Return_GW": inj["return_gw"],
            "Return_Est": inj["return_label"],
            "Price": float(row.get("Price", 0.0)),
            "Past_PPG": past_ppg,
            "Override_Active": has_override,
            "Buzz_Tag": b_tag,
            "Buzz_Score": b_score,
            "Buzz_Mentions": b_mentions,
            "Buzz_Nudge_%": buzz_nudge_pct,
            "Buzz_Headline": b_heads[0] if b_heads else "",
        }

        cols_out["Season_xPts"].append(use_fit_state["s_xpts"])
        cols_out["Roll5_xPts"].append(st_curr["r5_xpts"])
        cols_out["Roll5_Mins"].append(int(st_curr["r5_mins"]))
        cols_out["Past_PPG"].append(past_ppg)
        cols_out["ROS_Val"].append(ros_val)
        cols_out["P60_Prob"].append(gw1_st_base["p_60"])
        cols_out["Exp_Mins_GW1"].append(exp_mins_gw1)
        cols_out["Fix1_Mult"].append(fix1_m)
        cols_out["Fix4_Mult"].append(fix4_m)
        cols_out["Fix6_Mult"].append(fix6_m)
        cols_out["GW1_Proj"].append(gw_pts_vec[0])
        cols_out["Proj_4GW"].append(proj4)
        cols_out["Proj_6GW"].append(proj6)
        cols_out["Luck_Gap"].append(luck_gap)
        cols_out["Return_GW"].append(inj["return_gw"] if inj["return_gw"] is not None else 0)
        cols_out["Return_Est"].append(inj["return_label"])
        cols_out["Override_Tag"].append("✎" if has_override else "")
        cols_out["Eye_Test_%"].append(ov_eye_pct)
        cols_out["Buzz_Tag"].append(b_tag)
        cols_out["Buzz_Score"].append(b_score)
        cols_out["Buzz_Mentions"].append(b_mentions)
        cols_out["Buzz_Nudge_%"].append(buzz_nudge_pct)
        cols_out["Buzz_Headline"].append(b_heads[0] if b_heads else "")

    for col_name, vals in cols_out.items():
        df[col_name] = vals
    df["Proj_Per_GW"] = df["Proj_4GW"] / 4.0

    fa_healthy = df[(df["Owner Name"] == "Free Agent") & (df["status"] == "a") & (~df["Is_Locked"])]
    if fa_healthy.empty:
        fa_healthy = df[(df["Owner Name"] == "Free Agent") & (df["status"] == "a")]
    baseline_map = fa_healthy.groupby("Pos")["Proj_Per_GW"].max().to_dict()
    df["Baseline"] = df["Pos"].map(baseline_map).fillna(0.0)
    df["VORP"] = df["Proj_Per_GW"] - df["Baseline"]

    for _, r in df[["id", "VORP"]].iterrows():
        p_meta[int(r["id"])]["VORP"] = float(r["VORP"])

    state = dict(base_state)
    state.update({
        "df": df,
        "p_gw6": p_gw6,
        "p_gw6_avail": p_gw6_avail,
        "p_gw1_if_plays": p_gw1_if_plays,
        "p_gw1_fixtures": p_gw1_fixtures,
        "p_gw1_breakdown": p_gw1_breakdown,
        "p_play_prob": p_play_prob,
        "p_pos": p_pos,
        "p_meta": p_meta,
        "active_overrides": copy.deepcopy(overrides),
    })
    return state


def apply_user_overrides(
    base_state: Dict[str, Any],
    overrides: Dict[int, Dict[str, Any]],
    buzz_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Recomputes all projections, VORP, ROS, and Glass-Box components with user
    xMins / Return-GW / Eye-Test overrides and optional live buzz_weight in <0.05s (no API calls).
    """
    st_in = dict(base_state)
    if buzz_weight is not None:
        st_in["_buzz_weight"] = float(buzz_weight)
    return _compile_projections(st_in, overrides=overrides)


# =============================================================================
# MASTER DATA PIPELINE & UNIFIED 6-GW PROJECTION BUILDER
# =============================================================================
def build_engine_state(
    league_id: int,
    odds_api_key: Optional[str] = None,
    market_weight: float = 0.75,
    enable_buzz: bool = True,
    buzz_weight: float = 0.06,
    raw_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fetches live FPL + Draft API data, trains the 50/50 Ensemble, and compiles unified v2.6 state."""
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
    own_cols = ["element", "owner"]
    own_clean = ownership_df.copy()
    if "status" in own_clean.columns:
        own_clean = own_clean.rename(columns={"status": "Draft_Status"})
        own_cols.append("Draft_Status")
    else:
        own_clean["Draft_Status"] = np.where(own_clean["owner"].notna(), "o", "a")
        own_cols.append("Draft_Status")

    df = (
        players
        .merge(draft_map, on="code", how="left")
        .merge(own_clean[own_cols], left_on="draft_id", right_on="element", how="left")
        .merge(managers, left_on="owner", right_on="entry_id", how="left")
    )
    df["Owner Name"] = df["entry_name"].fillna("Free Agent")
    df["Draft_Status"] = df["Draft_Status"].fillna(
        pd.Series(np.where(df["Owner Name"] != "Free Agent", "o", "a"), index=df.index)
    ).astype(str).str.lower()
    df["Is_Locked"] = df["Draft_Status"] == "l"

    num_cols = [
        "minutes", "form", "points_per_game", "bonus", "yellow_cards", "red_cards",
        "expected_goals_per_90", "expected_assists_per_90",
        "expected_goals_conceded_per_90", "defensive_contribution_per_90", "saves_per_90",
        "now_cost", "selected_by_percent",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0.0)

    df["Price"] = df["now_cost"] / 10.0
    if "news" not in df.columns:
        df["news"] = ""
    df["news"] = df["news"].fillna("").astype(str)

    # Set-piece badges & #1 penalty taker flags
    sp_pairs = [build_set_piece_badge(r) for _, r in df.iterrows()]
    df["Set_Pieces"] = [p[0] for p in sp_pairs]
    df["_is_pen1"] = [p[1] for p in sp_pairs]

    id_to_short = teams_df.set_index("id")["short_name"].to_dict()
    df["Team"] = df["team"].map(id_to_short).fillna("UNK")

    # Carefully handle null chance_of_playing_next_round per FPL API behavior
    raw_chance = pd.to_numeric(df.get("chance_of_playing_next_round"), errors="coerce")
    df["Play_Prob"] = np.where(
        df["status"] == "a",
        1.0,
        np.where(
            raw_chance.notna(),
            raw_chance.fillna(0.0) / 100.0,
            np.where(df["status"] == "d", 0.50, 0.0),
        ),
    )

    # Parse kickoff timestamps for intelligent return-date mapping
    if "kickoff_time" in fixtures_df.columns:
        fixtures_df["_ko_dt"] = pd.to_datetime(fixtures_df["kickoff_time"], utc=True, errors="coerce")
    else:
        fixtures_df["_ko_dt"] = pd.NaT

    events_list = classic.get("events", []) or []
    next_ev = next((ev for ev in events_list if ev.get("is_next")), None)
    if next_ev and next_ev.get("id") is not None:
        next_gw = int(next_ev["id"])
        upcoming = fixtures_df[(fixtures_df["event"].notna()) & (fixtures_df["event"] >= next_gw)].copy()
    else:
        upcoming = fixtures_df[(fixtures_df["finished"] == False) & (fixtures_df["event"].notna())].copy()
        next_gw = int(upcoming["event"].min()) if not upcoming.empty else 38
    gws_6 = [next_gw + i for i in range(6)]
    gws_4 = gws_6[:4]

    # Reference date = 2 days before next_gw kickoff (or UTC now if kickoff missing)
    gw1_ko_series = upcoming.loc[upcoming["event"] == next_gw, "_ko_dt"].dropna()
    if not gw1_ko_series.empty:
        ref_date = gw1_ko_series.min() - pd.Timedelta(days=2)
    else:
        ref_date = pd.Timestamp.now(tz="UTC")

    gw_median_dates: List[pd.Timestamp] = []
    for w_idx, g in enumerate(gws_6):
        ko_s = upcoming.loc[upcoming["event"] == g, "_ko_dt"].dropna()
        if not ko_s.empty:
            gw_median_dates.append(ko_s.median())
        else:
            gw_median_dates.append(ref_date + pd.Timedelta(days=2 + 7 * w_idx))

    # Pull BOTH history AND history_past in the exact same element-summary call
    if raw_bundle is not None and "hist_cache" in raw_bundle:
        hist_cache = raw_bundle["hist_cache"]
        past_cache = raw_bundle.get("past_cache", {})
    else:
        active_mask = (
            (df["Owner Name"] != "Free Agent")
            | (df["minutes"] >= 90)
            | (df["form"] >= 1.5)
            | (df["Price"] >= 6.0)
        )
        fetch_ids = df.loc[active_mask, "id"].astype(int).tolist()

        def _fetch_summary(pid: int) -> Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]]]:
            try:
                js = session.get(f"https://fantasy.premierleague.com/api/element-summary/{pid}/", timeout=10).json()
                return pid, js.get("history", []), js.get("history_past", [])
            except Exception:
                return pid, [], []

        with ThreadPoolExecutor(max_workers=6) as ex:
            fetched = list(ex.map(_fetch_summary, fetch_ids))
        hist_cache = {pid: h for pid, h, _ in fetched}
        past_cache = {pid: ph for pid, _, ph in fetched}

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

    # Optional GW1 Live Bookmaker Odds Anchor (Team 1X2/Totals + Anytime Goalscorer Props)
    if raw_bundle is not None and "market_lambdas" in raw_bundle:
        market_lambdas = raw_bundle["market_lambdas"]
        market_df = raw_bundle.get("market_df", pd.DataFrame())
        odds_status = raw_bundle.get("odds_status", "Mock Odds")
        player_mkt_xg = raw_bundle.get("player_mkt_xg", {})
    else:
        market_lambdas, market_df, odds_status, event_map = fetch_odds_api_gw1(
            odds_api_key, teams_df, upcoming, next_gw, session
        )
        player_mkt_xg, rem_after_props = fetch_anytime_goalscorer_odds(
            odds_api_key, event_map, df, session
        )
        if player_mkt_xg and odds_status.startswith("Active"):
            rem_txt = f" | credits left: {rem_after_props}" if rem_after_props is not None else ""
            odds_status = f"Active ({len(market_lambdas)} matches + {len(player_mkt_xg)} Anytime Scorers{rem_txt})"

    # Live Online News & Community Buzz (BBC, Sky, Guardian RSS + Reddit r/FantasyPL & r/DraftEPL)
    mock_buzz = raw_bundle.get("mock_buzz_items") if raw_bundle is not None else None
    buzz_map, buzz_feed_df, buzz_status = fetch_online_buzz_signals(
        players_df=df,
        teams_df=teams_df,
        session=session,
        enable_buzz=enable_buzz,
        mock_items=mock_buzz,
    )

    # Build each team's full chronological kickoff schedule to detect <=3.5 day fixture congestion
    team_all_ko: Dict[int, List[pd.Timestamp]] = {}
    if "_ko_dt" in fixtures_df.columns:
        valid_ko = fixtures_df[fixtures_df["_ko_dt"].notna()].sort_values("_ko_dt")
        for _, m_ko in valid_ko.iterrows():
            dt_v = m_ko["_ko_dt"]
            team_all_ko.setdefault(int(m_ko["team_h"]), []).append(dt_v)
            team_all_ko.setdefault(int(m_ko["team_a"]), []).append(dt_v)

    def _rest_days_before(team_id: int, ko_dt: pd.Timestamp) -> float:
        kos = team_all_ko.get(team_id, [])
        prev = [d for d in kos if d < ko_dt - pd.Timedelta(hours=12)]
        if not prev:
            return 7.0
        return float((ko_dt - prev[-1]).total_seconds() / 86400.0)

    # Precompute upcoming fixtures per team per GW (with kickoff dates, rest_days & opponent short names)
    team_gw_fixtures: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    gw1_fixture_lambdas: Dict[int, Dict[str, Any]] = {}

    for w_idx, g in enumerate(gws_6):
        sub_g = upcoming[upcoming["event"] == g]
        for _, m in sub_g.iterrows():
            fid = int(m.get("id", 0) or 0)
            th, ta = int(m["team_h"]), int(m["team_a"])
            ko_dt = m["_ko_dt"] if pd.notna(m["_ko_dt"]) else gw_median_dates[w_idx]
            mkt_pair = market_lambdas.get((th, ta)) if g == next_gw else None
            mw = market_weight if mkt_pair is not None else 0.0

            ah, dh, l_h_gf, l_h_gc, od_h, oa_h = _fixture_factors(
                th, ta, True, live_ratings, live_lg_h, live_lg_a, mkt_pair, mw
            )
            aa, da, l_a_gf, l_a_gc, od_a, oa_a = _fixture_factors(
                ta, th, False, live_ratings, live_lg_h, live_lg_a, mkt_pair, mw
            )
            team_gw_fixtures.setdefault((th, g), []).append({
                "fid": fid, "opp": ta, "opp_short": id_to_short.get(ta, "UNK"),
                "was_home": True, "kickoff_dt": ko_dt, "rest_days": _rest_days_before(th, ko_dt),
                "att_mult": ah, "def_mult": dh, "lam_gf": l_h_gf, "lam_gc": l_h_gc,
                "opp_def_weak": od_h, "opp_att_str": oa_h,
            })
            team_gw_fixtures.setdefault((ta, g), []).append({
                "fid": fid, "opp": th, "opp_short": id_to_short.get(th, "UNK"),
                "was_home": False, "kickoff_dt": ko_dt, "rest_days": _rest_days_before(ta, ko_dt),
                "att_mult": aa, "def_mult": da, "lam_gf": l_a_gf, "lam_gc": l_a_gc,
                "opp_def_weak": od_a, "opp_att_str": oa_a,
            })
            if g == next_gw:
                gw1_fixture_lambdas[fid] = {
                    "fid": fid, "team_h": th, "team_a": ta,
                    "lam_h": l_h_gf, "lam_a": l_a_gf,
                    "source": "Market+xG" if mkt_pair else "xG Ratings",
                }

    # Precompute current & when-fit player states + prior-season & price priors
    player_states_curr: Dict[int, Dict[str, float]] = {}
    player_states_fit: Dict[int, Dict[str, float]] = {}
    player_past_ppg: Dict[int, float] = {}
    player_price_prior: Dict[int, float] = {}

    # Compute positional price percentiles to map now_cost cleanly onto ROS xPts scale (2.2..5.5)
    pos_price_stats: Dict[str, Tuple[float, float]] = {}
    for pos_k in ("GKP", "DEF", "MID", "FWD"):
        p_vals = df.loc[(df["Pos"] == pos_k) & (df["Price"] > 0), "Price"]
        if len(p_vals) >= 5:
            pos_price_stats[pos_k] = (float(p_vals.quantile(0.20)), float(p_vals.quantile(0.95)))
        else:
            pos_price_stats[pos_k] = (4.5, 9.5)

    for _, row in df.iterrows():
        pid = int(row["id"])
        pos = str(row["Pos"])
        hist = hist_cache.get(pid, [])
        player_states_curr[pid] = _compute_player_state_from_hist(hist, pos, strip_trailing_dnps=False)
        player_states_fit[pid] = _compute_player_state_from_hist(hist, pos, strip_trailing_dnps=True)
        past_p90, _ = compute_past_season_baseline(past_cache.get(pid, []))
        player_past_ppg[pid] = past_p90

        p_lo, p_hi = pos_price_stats[pos]
        pr_norm = float(np.clip((float(row["Price"]) - p_lo) / max(0.5, p_hi - p_lo), 0.0, 1.25))
        player_price_prior[pid] = 2.4 + 2.7 * pr_norm  # maps budget starter -> ~2.4, premium star -> ~5.1-5.8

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

    base_state = {
        "_raw_df": df,
        "_v1_p": v1_p,
        "_ridge_model": ridge_model,
        "_team_gw_fixtures": team_gw_fixtures,
        "_player_states_curr": player_states_curr,
        "_player_states_fit": player_states_fit,
        "_player_past_ppg": player_past_ppg,
        "_player_price_prior": player_price_prior,
        "_player_mkt_xg": player_mkt_xg,
        "_market_weight": market_weight,
        "_buzz_weight": buzz_weight if enable_buzz else 0.0,
        "buzz_map": buzz_map,
        "buzz_feed_df": buzz_feed_df,
        "buzz_status": buzz_status,
        "_gw_median_dates": gw_median_dates,
        "_ref_date": ref_date,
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
        "gw1_fixture_lambdas": gw1_fixture_lambdas,
        "market_df": market_df,
        "odds_status": odds_status,
        "team_ratings_df": team_ratings_df,
        "backtest": bt_out,
    }

    return _compile_projections(base_state, overrides=None)


# =============================================================================
# 6-GW SPLIT FIXTURE TICKER (ATTACK vs. DEFENSE)
# =============================================================================
def compute_fixture_ticker(state: Dict[str, Any], mode: str = "Attack") -> pd.DataFrame:
    """
    Builds a 20-team 6-GW fixture ticker using zero-lookahead xG/xGC ratings (+ GW1 odds).
    mode in {'Attack', 'Defense', 'Combined'}. Higher ease score = softer upcoming schedule.
    """
    teams_df = state["teams_df"]
    gws_6 = state["gws_6"]
    team_gw_fixtures = state["_team_gw_fixtures"]

    rows = []
    for _, t in teams_df.iterrows():
        tid = int(t["id"])
        rec: Dict[str, Any] = {"Team": str(t["short_name"])}
        eases = []
        for g in gws_6:
            fl = team_gw_fixtures.get((tid, g), [])
            if not fl:
                rec[f"GW {g}"] = "BLANK"
                eases.append(0.0)
                continue
            labels = []
            gw_ease = 0.0
            for fx in fl:
                venue = "H" if fx["was_home"] else "A"
                labels.append(f"{fx['opp_short']} ({venue})")
                att_e = fx["att_mult"]
                def_e = 1.0 / max(0.55, fx["def_mult"])
                if mode == "Attack":
                    gw_ease += att_e
                elif mode == "Defense":
                    gw_ease += def_e
                else:
                    gw_ease += 0.5 * att_e + 0.5 * def_e
            rec[f"GW {g}"] = " + ".join(labels)
            eases.append(gw_ease)

        rec["Next4_Ease"] = float(np.mean(eases[:4]))
        rec["Next6_Ease"] = float(np.mean(eases))
        rows.append(rec)

    ticker_df = pd.DataFrame(rows).sort_values("Next4_Ease", ascending=False).reset_index(drop=True)
    return ticker_df


# =============================================================================
# LINEUP OPTIMIZER & HORIZON SIMULATOR
# =============================================================================
def optimize_lineup(state: Dict[str, Any], team_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, str, float]:
    """Selects optimal Starting XI across all 8 legal formations on unified calibrated GW1_Proj."""
    df = state["df"]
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


def sim_xi_weighted(
    state: Dict[str, Any],
    roster_ids: set,
    weights: Tuple[float, ...] = DECAY_4GW_WEIGHTS,
    scale: float = 4.0,
) -> float:
    """Computes time-weighted Starting-XI score across len(weights) GWs, scaled to 4-GW-equivalent points."""
    wk = sim_xi_weekly_breakdown(state, roster_ids, len(weights))
    return float(scale * sum(w * pts for w, pts in zip(weights, wk)))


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
    """Match-level correlated Monte Carlo with shared clean sheets & exact auto-subs."""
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
                    "Bench_Out": f"{p_meta[st_id]['display_name']} ({p_meta[st_id]['status']})",
                    "Start_In": f"{p_meta[sub1]['display_name']} ({p_meta[sub1]['status']})",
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
# WAIVER SUITE + MULTI-MOVE QUEUE SIMULATOR + RETURNING FA STASH RADAR
# =============================================================================
def run_waiver_suite(
    state: Dict[str, Any],
    my_team: str,
    protect_players: Optional[List[str]] = None,
    protect_injured_min_xpts: float = 3.2,
    enable_ros_guard: bool = True,
    ros_weight: float = 2.5,
    max_ros_downgrade: float = 0.50,
    include_returning_fas: bool = True,
    waiver_mode: str = "hybrid",
    hide_locked: bool = True,
) -> Dict[str, Any]:
    df = state["df"]
    p_gw6 = state["p_gw6"]
    p_pos = state["p_pos"]
    p_meta = state["p_meta"]
    rosters = state["rosters"]
    league_teams = state["league_teams"]
    entries_df = state["entries_df"]
    league_details = state["league_details"]
    gws_4 = state["gws_4"]
    protect_set = set(protect_players or [])

    def is_protected(pid: int) -> bool:
        meta = p_meta[pid]
        if meta["web_name"] in protect_set:
            return True
        if meta["status"] in ("i", "s", "d") and (meta["ROS"] >= protect_injured_min_xpts or meta["Season_xPts"] >= protect_injured_min_xpts):
            return True
        return False

    sample_ok = (df["minutes"] >= 180) | (df["Roll5_Mins"] >= 150) | (df["Past_PPG"] >= 3.2)
    if include_returning_fas:
        # Include healthy FAs + doubtful/suspended/injured FAs returning within the next 4 GWs!
        fa_eligible = (
            (df["Owner Name"] == "Free Agent")
            & sample_ok
            & (
                (df["status"] == "a")
                | (
                    df["status"].isin(["d", "s", "i"])
                    & (df["Return_GW"] > 0)
                    & (df["Return_GW"] <= gws_4[-1])
                )
            )
        )
    else:
        fa_eligible = (df["Owner Name"] == "Free Agent") & (df["status"] == "a") & sample_ok

    locked_mask = df["Is_Locked"] if "Is_Locked" in df.columns else pd.Series(False, index=df.index)
    n_locked_fas = int(((df["Owner Name"] == "Free Agent") & locked_mask).sum())
    if hide_locked:
        fa_eligible = fa_eligible & (~locked_mask)

    mode = str(waiver_mode or "hybrid").lower().strip()
    if mode not in ("hybrid", "stream", "flat"):
        mode = "hybrid"
    mode_labels = {
        "hybrid": "Hybrid (45/25/18/12 + ROS)",
        "stream": "1-GW Stream (This Week Only)",
        "flat": "Flat 4-GW + ROS",
    }
    mode_label = mode_labels[mode]

    fa_df = df[fa_eligible].copy()
    top_fa_by_pos: Dict[str, List[int]] = {}
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        pos_sub = fa_df[fa_df["Pos"] == pos]
        if mode == "stream":
            ids_gw1 = pos_sub.sort_values("GW1_Proj", ascending=False).head(12)["id"].astype(int).tolist()
            ids_4gw = pos_sub.sort_values("Proj_4GW", ascending=False).head(6)["id"].astype(int).tolist()
            cand_ids = list(dict.fromkeys(ids_gw1 + ids_4gw))[:16]
        elif mode == "hybrid":
            ids_4gw = pos_sub.sort_values("Proj_4GW", ascending=False).head(11)["id"].astype(int).tolist()
            ids_gw1 = pos_sub.sort_values("GW1_Proj", ascending=False).head(6)["id"].astype(int).tolist()
            cand_ids = list(dict.fromkeys(ids_4gw + ids_gw1))[:16]
        else:
            cand_ids = pos_sub.sort_values("Proj_4GW", ascending=False).head(14)["id"].astype(int).tolist()
        top_fa_by_pos[pos] = cand_ids

    def _horizon_score(roster_ids: set) -> float:
        if mode == "stream":
            return sim_xi_horizon(state, roster_ids, 1)
        if mode == "hybrid":
            return sim_xi_weighted(state, roster_ids, DECAY_4GW_WEIGHTS, scale=4.0)
        return sim_xi_horizon(state, roster_ids, 4)

    eff_ros_w = (0.35 if mode == "stream" else ros_weight) if enable_ros_guard else 0.0
    min_h_gain = 0.15 if mode == "stream" else 0.20
    min_net = 0.15 if mode == "stream" else 0.25

    def best_moves_for_team(
        team_name: str,
        top_n: Optional[int] = 15,
        apply_thresholds: bool = True,
    ) -> pd.DataFrame:
        base4 = sim_xi_horizon(state, rosters[team_name], 4)
        base1 = sim_xi_horizon(state, rosters[team_name], 1)
        base_dec = sim_xi_weighted(state, rosters[team_name], DECAY_4GW_WEIGHTS, scale=4.0)
        rows = []
        for drop_id in rosters[team_name]:
            if team_name == my_team and is_protected(drop_id):
                continue
            if team_name != my_team and p_meta[drop_id]["status"] in ("i", "s", "d") and p_meta[drop_id]["ROS"] >= protect_injured_min_xpts:
                continue
            pos = p_pos[drop_id]
            drop_ros = p_meta[drop_id]["ROS"]
            for add_id in top_fa_by_pos[pos]:
                ros_delta = p_meta[add_id]["ROS"] - drop_ros
                if apply_thresholds and enable_ros_guard and ros_delta < -max_ros_downgrade:
                    continue
                new_r = (rosters[team_name] - {drop_id}) | {add_id}
                wk_new = sim_xi_weekly_breakdown(state, new_r, 4)
                g1 = wk_new[0] - base1
                g4 = sum(wk_new) - base4
                g_dec = float(4.0 * sum(w * pts for w, pts in zip(DECAY_4GW_WEIGHTS, wk_new))) - base_dec

                h_gain = g1 if mode == "stream" else (g_dec if mode == "hybrid" else g4)
                net_score = h_gain + (eff_ros_w * ros_delta)
                qualifies = (h_gain > min_h_gain) and (net_score > min_net) and (
                    (not enable_ros_guard) or (ros_delta >= -max_ros_downgrade)
                )
                if (not apply_thresholds) or qualifies:
                    fa_m = p_meta[add_id]
                    ret_tag = "" if fa_m["status"] == "a" else f" [{fa_m['Return_Est']}]"
                    lock_tag = " 🔒 Locked" if fa_m.get("Is_Locked", False) else ""
                    rows.append({
                        "Pos": pos,
                        "Drop": f"{p_meta[drop_id]['display_name']} ({p_meta[drop_id]['status']})",
                        "Drop_ID": drop_id,
                        "Add_FA": f"{fa_m['display_name']} ({fa_m['Team']}){ret_tag}{lock_tag}",
                        "Add_ID": add_id,
                        "Set_Pieces": fa_m["Set_Pieces"],
                        "Net_Score": net_score,
                        "Hybrid_XI_Gain": g_dec,
                        "4GW_XI_Gain": g4,
                        "ROS_Delta": ros_delta,
                        "GW1_XI_Gain": g1,
                        "FA_4GW_Pts": fa_m["Proj_4GW"],
                        "FA_Fix4": fa_m["Fix4"],
                        "_qualifies": qualifies,
                    })
        if not rows:
            return pd.DataFrame()
        out_df = pd.DataFrame(rows).sort_values("Net_Score", ascending=False).reset_index(drop=True)
        return out_df.head(top_n).reset_index(drop=True) if top_n is not None else out_df

    my_all_moves = best_moves_for_team(my_team, top_n=None, apply_thresholds=False)
    if not my_all_moves.empty:
        my_waivers = my_all_moves[my_all_moves["_qualifies"]].drop(columns=["_qualifies"]).head(25).reset_index(drop=True)
    else:
        my_waivers = pd.DataFrame()

    # 6-GW GKP Rotation Finder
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
                "Primary_GKP": p_meta[gk1]["display_name"],
                "Partner_GKP": f"{p_meta[cid]['display_name']} ({'CURRENT' if cid == gk2_curr else p_meta[cid]['Team']})",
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

    # 6-GW DEF Rotation Finder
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
                "Drop_DEF": f"{p_meta[weak_def]['display_name']} ({p_meta[weak_def]['status']})",
                "Add_Rot_DEF": f"{p_meta[fid]['display_name']} ({p_meta[fid]['Team']})",
                "6GW_XI_Gain": g6,
                "ROS_Delta": p_meta[fid]["ROS"] - p_meta[weak_def]["ROS"],
                "Weeks_Top3_DEF": wks_top3,
                "FA_Fix6": p_meta[fid]["Fix6"],
            })
    def_rot_df = (
        pd.DataFrame(def_rot_rows).sort_values("6GW_XI_Gain", ascending=False).head(8).reset_index(drop=True)
        if def_rot_rows else pd.DataFrame()
    )

    # Rival Waiver Snipe Radar & Round-2 Demand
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
            g_col = "GW1_XI_Gain" if mode == "stream" else ("Hybrid_XI_Gain" if mode == "hybrid" else "4GW_XI_Gain")
            g_tag = "GW1" if mode == "stream" else ("Hyb" if mode == "hybrid" else "4GW")
            radar_rows.append({
                "Pick": f"#{pick_num}",
                "Manager": tm + (" (YOU)" if tm == my_team else (" [AHEAD]" if picks_ahead else "")),
                "Top_Target_1": f"{t1['Add_FA']} [{t1['Pos']}] (+{t1[g_col]:.2f} {g_tag})",
                "Likely_Drop_1": t1["Drop"],
                "Backup_Target_2": f"{t2['Add_FA']} [{t2['Pos']}] (+{t2[g_col]:.2f} {g_tag})" if t2 is not None else "-",
            })
        else:
            radar_rows.append({
                "Pick": f"#{pick_num}", "Manager": tm,
                "Top_Target_1": "None", "Likely_Drop_1": "-", "Backup_Target_2": "-",
            })

    def _classify(aid: int, qualifies: bool = True) -> str:
        if not qualifies:
            return "LATERAL / MARGINAL"
        aid = int(aid)
        dem = rival_demand.get(aid, 0)
        if aid in ahead_targets:
            return "SNIPE RISK (Rival Ahead)"
        if dem >= 2:
            return "CLAIM #1 (Won't Survive R2)"
        if dem == 1:
            return "MODERATE (1 Rival Wants)"
        return "ROUND-2 SAFE (0 Demand)"

    pr_cols = [
        "Pos", "Add_FA", "Drop", "Set_Pieces", "Net_Score",
        "GW1_XI_Gain", "Hybrid_XI_Gain", "4GW_XI_Gain",
        "ROS_Delta", "Rival_Demand", "Claim_Priority",
        "Drop_ID", "Add_ID",
    ]

    priority_df = pd.DataFrame()
    if not my_waivers.empty:
        my_top_u = my_waivers.drop_duplicates(subset=["Add_ID"]).head(10).copy()
        my_top_u["Rival_Demand"] = my_top_u["Add_ID"].map(lambda aid: f"{rival_demand.get(int(aid), 0)}/{n_rivals} rivals")
        my_top_u["Claim_Priority"] = my_top_u["Add_ID"].map(lambda aid: _classify(aid, True))
        priority_df = my_top_u[pr_cols].reset_index(drop=True)

    # Per-position top waiver targets (top 6 unique FAs per position so FWD/DEF/GKP are never crowded out by MID)
    priority_by_pos: Dict[str, pd.DataFrame] = {}
    for pos_k in ("FWD", "MID", "DEF", "GKP"):
        if not my_all_moves.empty:
            sub_p = my_all_moves[my_all_moves["Pos"] == pos_k].copy()
            if not sub_p.empty:
                # Prioritize qualifying upgrades first, then best available swaps at that position
                sub_p = sub_p.sort_values(["_qualifies", "Net_Score"], ascending=[False, False])
                sub_u = sub_p.drop_duplicates(subset=["Add_ID"]).head(6).copy()
                sub_u["Rival_Demand"] = sub_u["Add_ID"].map(lambda aid: f"{rival_demand.get(int(aid), 0)}/{n_rivals} rivals")
                sub_u["Claim_Priority"] = [
                    _classify(int(aid), bool(q))
                    for aid, q in zip(sub_u["Add_ID"], sub_u["_qualifies"])
                ]
                priority_by_pos[pos_k] = sub_u[pr_cols].reset_index(drop=True)
            else:
                priority_by_pos[pos_k] = pd.DataFrame()
        else:
            priority_by_pos[pos_k] = pd.DataFrame()

    # Auto-find best 2-move waiver combo (distinct drop & distinct add) under active mode
    best_2move = None
    if not my_waivers.empty and len(my_waivers) >= 2:
        cands = my_waivers.head(10).to_dict("records")
        base_h = _horizon_score(rosters[my_team])
        base1_m = sim_xi_horizon(state, rosters[my_team], 1)
        base4_m = sim_xi_horizon(state, rosters[my_team], 4)
        best_score_2 = -999.0
        h_key = "GW1_XI_Gain" if mode == "stream" else ("Hybrid_XI_Gain" if mode == "hybrid" else "4GW_XI_Gain")
        min_extra = 0.20 if mode == "stream" else 0.35

        for a, b in combinations(cands, 2):
            if a["Drop_ID"] == b["Drop_ID"] or a["Add_ID"] == b["Add_ID"]:
                continue
            new_r = (rosters[my_team] - {int(a["Drop_ID"]), int(b["Drop_ID"])}) | {int(a["Add_ID"]), int(b["Add_ID"])}
            h_comb = _horizon_score(new_r) - base_h
            ros_comb = float(a["ROS_Delta"] + b["ROS_Delta"])
            sc2 = h_comb + (eff_ros_w * ros_comb)
            best_single = max(float(a[h_key]), float(b[h_key]))
            if h_comb > best_single + min_extra and sc2 > best_score_2:
                best_score_2 = sc2
                dem_a = rival_demand.get(int(a["Add_ID"]), 0) + (3 if int(a["Add_ID"]) in ahead_targets else 0)
                dem_b = rival_demand.get(int(b["Add_ID"]), 0) + (3 if int(b["Add_ID"]) in ahead_targets else 0)
                first, second = (a, b) if dem_a >= dem_b else (b, a)
                best_2move = {
                    "claim_1": first,
                    "claim_2": second,
                    "combined_horizon_gain": h_comb,
                    "combined_gw1_gain": sim_xi_horizon(state, new_r, 1) - base1_m,
                    "combined_4gw_gain": sim_xi_horizon(state, new_r, 4) - base4_m,
                    "combined_ros_delta": ros_comb,
                    "new_roster": new_r,
                }

    # Returning Free-Agent Stash Radar (high-ROS injured/suspended FAs returning soon)
    stash_mask = (
        (df["Owner Name"] == "Free Agent")
        & (df["status"].isin(["i", "d", "s"]))
        & (df["ROS_Val"] >= 3.2)
    )
    if hide_locked:
        stash_mask = stash_mask & (~locked_mask)
    stash_fa = df[stash_mask].sort_values(["ROS_Val", "Proj_6GW"], ascending=[False, False]).head(8).copy()
    if not stash_fa.empty and not hide_locked:
        stash_fa["web_name"] = np.where(stash_fa["Is_Locked"], stash_fa["web_name"] + " 🔒", stash_fa["web_name"])
    returning_fas_df = stash_fa[[
        "web_name", "Pos", "Team", "status", "Return_Est", "ROS_Val", "Proj_4GW", "Proj_6GW", "Set_Pieces", "news"
    ]].reset_index(drop=True) if not stash_fa.empty else pd.DataFrame()

    return {
        "waivers_df": my_waivers.drop(columns=["Add_ID", "Drop_ID"]) if not my_waivers.empty else pd.DataFrame(),
        "priority_df": priority_df,
        "priority_by_pos": priority_by_pos,
        "gkp_rot_df": gkp_rot_df,
        "def_rot_df": def_rot_df,
        "radar_df": pd.DataFrame(radar_rows),
        "waiver_order": waiver_order,
        "order_src": order_src,
        "my_pick_num": my_pick_num,
        "best_2move": best_2move,
        "returning_fas_df": returning_fas_df,
        "waiver_mode": mode,
        "waiver_mode_label": mode_label,
        "hide_locked": hide_locked,
        "n_locked_fas": n_locked_fas,
    }


def simulate_waiver_queue(
    state: Dict[str, Any],
    my_team: str,
    moves: List[Tuple[int, int]],
    n_sims: int = 3000,
) -> Dict[str, Any]:
    """
    Simulates 1 to 3 chained waiver claims [(drop_id, add_id), ...] on combined
    4-GW / 6-GW Starting XIs, ROS delta, and Correlated Monte Carlo Top-Score%.
    """
    p_meta = state["p_meta"]
    rosters = state["rosters"]
    gws_4 = state["gws_4"]

    if not moves:
        return {"valid": False, "error": "Add at least one Drop/Add move to simulate."}

    new_roster = set(rosters[my_team])
    seen_drops, seen_adds = set(), set()
    ros_delta = 0.0

    for d_id, a_id in moves:
        if d_id in seen_drops or a_id in seen_adds:
            return {"valid": False, "error": "Duplicate drop or add player in queue."}
        if d_id not in new_roster:
            return {"valid": False, "error": f"{p_meta[d_id]['web_name']} is not on your roster."}
        if p_meta[d_id]["Pos"] != p_meta[a_id]["Pos"]:
            return {
                "valid": False,
                "error": f"Position mismatch: cannot drop {p_meta[d_id]['Pos']} ({p_meta[d_id]['web_name']}) for {p_meta[a_id]['Pos']} ({p_meta[a_id]['web_name']}).",
            }
        new_roster.remove(d_id)
        new_roster.add(a_id)
        seen_drops.add(d_id)
        seen_adds.add(a_id)
        ros_delta += p_meta[a_id]["ROS"] - p_meta[d_id]["ROS"]

    before_w = sim_xi_weekly_breakdown(state, rosters[my_team], 4)
    after_w = sim_xi_weekly_breakdown(state, new_roster, 4)
    before_6 = sim_xi_horizon(state, rosters[my_team], 6)
    after_6 = sim_xi_horizon(state, new_roster, 6)

    mc_before = run_correlated_monte_carlo(state, my_team, n_sims=n_sims)
    mc_after = run_correlated_monte_carlo(state, my_team, n_sims=n_sims, custom_my_roster=new_roster)

    weekly_df = pd.DataFrame({
        "Gameweek": [f"GW {g}" for g in gws_4],
        "Before_XI": before_w,
        "After_XI": after_w,
        "Gain": [a - b for a, b in zip(after_w, before_w)],
    })

    return {
        "valid": True,
        "gw1_gain": after_w[0] - before_w[0],
        "gain_4gw": sum(after_w) - sum(before_w),
        "gain_6gw": after_6 - before_6,
        "ros_delta": ros_delta,
        "mc_mean_delta": mc_after["my_mean"] - mc_before["my_mean"],
        "mc_top_delta": mc_after["my_top_score_pct"] - mc_before["my_top_score_pct"],
        "weekly_df": weekly_df,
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
                            "You_Give": m["web_name"],
                            "You_Get": r["web_name"],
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
                            "You_Give": f"{ma['web_name']} + {mb['web_name']}",
                            "You_Get": f"{ra['web_name']} + {rb['web_name']}",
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
    """Evaluates any legal 1-for-1, 2-for-2, or 3-for-3 custom trade on 4-GW Starting XIs & ROS."""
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
# POWER RANKINGS & AUTOMATED WEEKLY ACTION PLAN
# =============================================================================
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


def build_weekly_action_plan(
    state: Dict[str, Any],
    my_team: str,
    mc: Dict[str, Any],
    ws: Dict[str, Any],
    tf: Dict[str, Any],
    pr_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Synthesizes all analytics modules into prioritized, plain-English weekly
    recommendations (Waiver Queue, Injury Watch, Best Trade Pitch, Lineup/Rotation, Stash Swings).
    """
    df = state["df"]
    next_gw = state["next_gw"]
    gws_4 = state["gws_4"]
    my_sq = df[df["Owner Name"] == my_team].copy()
    actions: List[Dict[str, str]] = []

    # 1. Waiver Priority Recommendation (aware of Hybrid / 1-GW Stream / Flat mode)
    w_mode = ws.get("waiver_mode", "hybrid")
    w_lbl = ws.get("waiver_mode_label", "Hybrid (45/25/18/12 + ROS)")
    if ws.get("best_2move"):
        b2 = ws["best_2move"]
        c1, c2 = b2["claim_1"], b2["claim_2"]
        if w_mode == "stream":
            gain_txt = f"Combined **+{b2['combined_gw1_gain']:.2f} GW {next_gw} XI pts** (4-GW: {b2['combined_4gw_gain']:+.2f}, ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)"
        elif w_mode == "hybrid":
            gain_txt = f"Combined **+{b2['combined_horizon_gain']:.2f} Hybrid XI pts** (GW {next_gw}: {b2['combined_gw1_gain']:+.2f}, 4-GW: {b2['combined_4gw_gain']:+.2f}, ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)"
        else:
            gain_txt = f"Combined **+{b2['combined_4gw_gain']:.2f} 4-GW XI pts** (GW {next_gw}: {b2['combined_gw1_gain']:+.2f}, ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)"
        actions.append({
            "category": f"Waiver Queue • {w_lbl}",
            "severity": "success",
            "headline": f"Claim #1: Add {c1['Add_FA']} (Drop {c1['Drop']}) → Claim #2: Add {c2['Add_FA']} (Drop {c2['Drop']})",
            "detail": f"{gain_txt}. Sequenced so your highest-demand target goes first.",
        })
    elif not ws["priority_df"].empty:
        top1 = ws["priority_df"].iloc[0]
        if w_mode == "stream":
            gain_txt = f"Adds **+{top1['GW1_XI_Gain']:.2f} GW {next_gw} XI pts** (4-GW: {top1['4GW_XI_Gain']:+.2f}, ROS Δ: {top1['ROS_Delta']:+.2f}/GW, Demand: {top1['Rival_Demand']})"
        elif w_mode == "hybrid":
            gain_txt = f"Adds **+{top1['Hybrid_XI_Gain']:.2f} Hybrid XI pts** (GW {next_gw}: {top1['GW1_XI_Gain']:+.2f}, 4-GW: {top1['4GW_XI_Gain']:+.2f}, ROS Δ: {top1['ROS_Delta']:+.2f}/GW, Demand: {top1['Rival_Demand']})"
        else:
            gain_txt = f"Adds **+{top1['4GW_XI_Gain']:.2f} 4-GW XI pts** (GW {next_gw}: {top1['GW1_XI_Gain']:+.2f}, ROS Δ: {top1['ROS_Delta']:+.2f}/GW, Demand: {top1['Rival_Demand']})"
        actions.append({
            "category": f"Top Waiver Claim • {w_lbl}",
            "severity": "success",
            "headline": f"Add {top1['Add_FA']} — Drop {top1['Drop']} [{top1['Claim_Priority']}]",
            "detail": f"{gain_txt}.",
        })
    else:
        actions.append({
            "category": "Waiver Wire",
            "severity": "info",
            "headline": "Hold your roster — no Free Agent clears your ROS Drop Guard",
            "detail": "Your current squad projects stronger over 4 GWs + ROS than available free agents under your protection settings.",
        })

    # 2. Intelligent Injury & Return Watch (Your Squad)
    inj_sq = my_sq[my_sq["status"].isin(["i", "d", "s"])].sort_values("ROS_Val", ascending=False)
    injury_watch_rows = []
    for _, r in inj_sq.iterrows():
        ros_v = float(r["ROS_Val"])
        p4 = float(r["Proj_4GW"])
        p6 = float(r["Proj_6GW"])
        rgw = int(r["Return_GW"])
        if ros_v >= 3.5 and (rgw > 0 or r["status"] in ("d", "s")):
            advice = "HOLD / STASH (Core starter returning)"
        elif ros_v >= 3.2:
            advice = "HOLD unless Return_GW > 4 wks (verify in Eye-Test tab)"
        elif p4 < 3.0 and ros_v < 3.0:
            advice = "CUT / STREAM (Low ROS + missed games)"
        else:
            advice = "MONITOR (Check Friday presser)"
        injury_watch_rows.append({
            "Player": r["web_name"],
            "Pos": r["Pos"],
            "Team": r["Team"],
            "Status": r["status"],
            "Return_Est": r["Return_Est"],
            "GW1_Proj": float(r["GW1_Proj"]),
            "4GW_Proj": p4,
            "6GW_Proj": p6,
            "When_Fit_ROS": ros_v,
            "News": r["news"] or "No news text",
            "Recommendation": advice,
        })
    injury_watch_df = pd.DataFrame(injury_watch_rows)

    if not injury_watch_df.empty:
        returning_soon = injury_watch_df[injury_watch_df["When_Fit_ROS"] >= 3.2]
        if not returning_soon.empty:
            names_str = ", ".join([f"{r['Player']} ({r['Return_Est']})" for _, r in returning_soon.iterrows()])
            actions.append({
                "category": "Injury Return Intelligence",
                "severity": "warning",
                "headline": f"Returning Core Assets: {names_str}",
                "detail": (
                    "The engine now factors their return timelines and fitness ramp-ups into GW2–GW6 projections instead of zeroing them out. "
                    "If you have newer press-conference news, update their exact `Return_GW` in the **Eye-Test & Injury Editor** tab."
                ),
            })

    # 3. Best Trade Offer to Send This Week
    if not tf["win_win"].empty:
        tr = tf["win_win"].iloc[0]
        actions.append({
            "category": "Best Trade Pitch (True Win-Win)",
            "severity": "success",
            "headline": f"Offer {tr['Rival']}: Give {tr['You_Give']} → Get {tr['You_Get']}",
            "detail": (
                f"Both Starting XIs gain (**You: +{tr['Your_4GW_XI_Gain']:.2f}**, **{tr['Rival']}: +{tr['Rival_4GW_XI_Gain']:.2f}** over 4 GWs; "
                f"your ROS Δ: {tr['ROS_Delta']:+.2f}/GW). Pitch angle: they get **+{tr['Rival_Form_Gain']:.1f}** hotter recent Form."
            ),
        })
    elif not tf["trades_2v2"].empty:
        tr = tf["trades_2v2"].iloc[0]
        actions.append({
            "category": "Top 2-for-2 Buy-Low Target",
            "severity": "info",
            "headline": f"Target {tr['Rival']}: Give {tr['You_Give']} → Get {tr['You_Get']}",
            "detail": (
                f"Adds **+{tr['Your_4GW_XI_Gain']:.2f}** 4-GW XI pts (ROS Δ: {tr['ROS_Delta']:+.2f}/GW, Luck Edge: {tr['Luck_Edge']:+.2f}). "
                f"Test counteroffers in the **Custom Trade Sandbox**."
            ),
        })
    elif not tf["trades_1v1"].empty:
        tr = tf["trades_1v1"].iloc[0]
        actions.append({
            "category": "Top 1-for-1 Upgrade",
            "severity": "info",
            "headline": f"Target {tr['Rival']}: Give {tr['You_Give']} → Get {tr['You_Get']}",
            "detail": f"Adds **+{tr['Your_4GW_XI_Gain']:.2f}** 4-GW XI pts (ROS Δ: {tr['ROS_Delta']:+.2f}/GW).",
        })

    # 4. GKP & DEF Rotation Check
    gkp_msg = "Hold your current GKP pair — no Free Agent improves your 6-GW rotation."
    if not ws["gkp_rot_df"].empty:
        top_gk = ws["gkp_rot_df"].iloc[0]
        if "(CURRENT)" not in str(top_gk["Partner_GKP"]) and float(top_gk["Gain_vs_Current"]) >= 0.40:
            gkp_msg = f"Upgrade backup GKP to **{top_gk['Partner_GKP']}** (+{top_gk['Gain_vs_Current']:.2f} pts over next 6 GWs, starts {int(top_gk['Partner_Starts_of_6'])}/6)."

    def_msg = ""
    if not ws["def_rot_df"].empty:
        top_def = ws["def_rot_df"].iloc[0]
        if float(top_def["6GW_XI_Gain"]) >= 1.25 and float(top_def["ROS_Delta"]) >= -0.25:
            def_msg = f" DEF streaming option: Swap **{top_def['Drop_DEF']} → {top_def['Add_Rot_DEF']}** (+{top_def['6GW_XI_Gain']:.2f} 6-GW XI, starts {int(top_def['Weeks_Top3_DEF'])}/6)."

    actions.append({
        "category": "Rotation & Depth Check",
        "severity": "info",
        "headline": gkp_msg,
        "detail": def_msg if def_msg else "Your defensive depth holds up well over the 6-GW window.",
    })

    # 4b. Online News & Community Buzz Alert (Your Squad)
    if "Buzz_Tag" in my_sq.columns:
        risk_sq = my_sq[my_sq["Buzz_Tag"] == "⚠️ Risk / News"]
        if not risk_sq.empty:
            r_list = [f"{r['web_name']} ({r['Buzz_Nudge_%']:+.1f}%)" for _, r in risk_sq.head(3).iterrows()]
            top_hl = str(risk_sq.iloc[0].get("Buzz_Headline", "") or "")
            actions.append({
                "category": "Online News & Buzz Alert",
                "severity": "warning",
                "headline": f"Watchlist Risk Flagged Online: {', '.join(r_list)}",
                "detail": f"Latest headline: **{top_hl}**. Projections were automatically nudged down — check **🔎 Tools & Intel → 📰 News & Buzz Radar** for full context.",
            })

    # 5. Upcoming Fixture Swing Free Agents (Teams in Top-5 Attack or Defense next 4 GWs)
    att_ticker = compute_fixture_ticker(state, mode="Attack")
    def_ticker = compute_fixture_ticker(state, mode="Defense")
    top5_att_teams = set(att_ticker.head(5)["Team"].tolist())
    top5_def_teams = set(def_ticker.head(5)["Team"].tolist())

    swing_mask = (
        (df["Owner Name"] == "Free Agent")
        & (df["status"] == "a")
        & (df["Proj_4GW"] >= 10.0)
        & (
            ((df["Pos"].isin(["MID", "FWD"])) & (df["Team"].isin(top5_att_teams)))
            | ((df["Pos"].isin(["GKP", "DEF"])) & (df["Team"].isin(top5_def_teams)))
        )
    )
    if ws.get("hide_locked", True) and "Is_Locked" in df.columns:
        swing_mask = swing_mask & (~df["Is_Locked"])
    swing_fa = df[swing_mask].sort_values("Proj_4GW", ascending=False).head(6).copy()
    if not swing_fa.empty and not ws.get("hide_locked", True) and "Is_Locked" in swing_fa.columns:
        swing_fa["web_name"] = np.where(swing_fa["Is_Locked"], swing_fa["web_name"] + " 🔒", swing_fa["web_name"])
    swing_fa_df = swing_fa[[
        "web_name", "Pos", "Team", "Proj_4GW", "ROS_Val", "Fix4_Mult", "Set_Pieces", "Luck_Gap"
    ]].reset_index(drop=True) if not swing_fa.empty else pd.DataFrame()

    # League standing snapshot (4-GW XI rank)
    my_pr_rank = int(pr_df.index[pr_df["Team"] == my_team][0]) + 1 if my_team in pr_df["Team"].values else 1
    leader_4gw = float(pr_df["Proj_4GW_XI"].max()) if not pr_df.empty else 0.0
    my_4gw = float(pr_df.loc[pr_df["Team"] == my_team, "Proj_4GW_XI"].iloc[0]) if my_team in pr_df["Team"].values else 0.0

    return {
        "actions": actions,
        "injury_watch_df": injury_watch_df,
        "swing_fa_df": swing_fa_df,
        "my_4gw_rank": my_pr_rank,
        "n_teams": len(pr_df),
        "gap_to_leader_4gw": my_4gw - leader_4gw,
        "my_4gw_xi": my_4gw,
    }
