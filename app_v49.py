"""
FPL Draft Analytics — Production Streamlit Web App (v4.9 Persistent Overrides & Per-Team Protected Players (Survives Team Switch & Refresh) + League-Wide AI Scout)
--------------------------------------------------------------------
Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    Push `app.py`, `engine.py`, and `requirements.txt` to GitHub and connect at share.streamlit.io
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import requests
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import engine

# =============================================================================
# PAGE CONFIG & CLEAN, READABLE STYLING
# =============================================================================
st.set_page_config(
    page_title="FPL Draft Command Center",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.25rem; padding-bottom: 2.2rem; max-width: 1280px; }
        div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
        div[data-testid="stMetricLabel"] { font-size: 0.85rem; opacity: 0.85; }
        .pill-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.75rem; }
        .pill {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.14);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.28);
        }
        .pill-green {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.30);
        }
        .pill-amber {
            background: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.32);
        }
        .action-card {
            padding: 0.9rem 1.05rem;
            border-radius: 0.6rem;
            margin-bottom: 0.65rem;
            border-left: 4px solid #3b82f6;
            background: rgba(59, 130, 246, 0.08);
        }
        .action-card-success {
            border-left-color: #10b981;
            background: rgba(16, 185, 129, 0.09);
        }
        .action-card-warning {
            border-left-color: #f59e0b;
            background: rgba(245, 158, 11, 0.10);
        }
        .action-cat {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-weight: 700;
            opacity: 0.8;
            margin-bottom: 0.2rem;
        }
        .action-title {
            font-size: 1.02rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .action-desc {
            font-size: 0.9rem;
            opacity: 0.92;
            line-height: 1.4;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# DISPLAY HELPERS (PLAIN-ENGLISH LABELS & STATUS BADGES)
# =============================================================================
STATUS_LABELS = {
    "a": "🟢 Fit",
    "d": "🟡 Doubtful",
    "i": "🔴 Injured",
    "s": "⛔ Suspended",
    "u": "⚫ Unavailable",
}


def fmt_status(series: pd.Series) -> pd.Series:
    return series.map(lambda s: STATUS_LABELS.get(str(s), str(s)))

def _rdylgn_cell_css(val, vmin: float, vmax: float) -> str:
    """Pure-Python Red-Yellow-Green cell background styler (zero matplotlib dependency)."""
    try:
        v = float(val)
        if np.isnan(v):
            return ""
    except Exception:
        return ""
    t = float(np.clip((v - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0))
    if t < 0.5:
        u = t / 0.5
        r = int(220 + (245 - 220) * u)
        g = int(53 + (196 - 53) * u)
        b = int(69 + (64 - 69) * u)
    else:
        u = (t - 0.5) / 0.5
        r = int(245 + (16 - 245) * u)
        g = int(196 + (185 - 196) * u)
        b = int(64 + (129 - 64) * u)
    return f"background-color: rgba({r}, {g}, {b}, 0.28);"


def _style_rdylgn(styler, subset: list[str], vmin: float, vmax: float):
    """Applies RdYlGn cell coloring across pandas 1.x/2.x/3.x without matplotlib."""
    fn = lambda v: _rdylgn_cell_css(v, vmin, vmax)
    if hasattr(styler, "map"):
        return styler.map(fn, subset=subset)
    return styler.applymap(fn, subset=subset)



def render_action_card(idx: int, category: str, headline: str, detail: str, severity: str = "info") -> None:
    cls = "action-card"
    if severity == "success":
        cls += " action-card-success"
    elif severity == "warning":
        cls += " action-card-warning"
    # Convert lightweight **bold** markdown inside detail to HTML <b> for clean card rendering
    parts = detail.split("**")
    detail_html = ""
    for i, part in enumerate(parts):
        detail_html += f"<strong>{part}</strong>" if i % 2 == 1 else part
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="action-cat">Step {idx} &bull; {category}</div>
            <div class="action-title">{headline}</div>
            <div class="action-desc">{detail_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )




# =============================================================================
# AI COACH (GOOGLE GEMINI API — GROUNDED IN LIVE ENGINE DATA)
# =============================================================================
def build_ai_coach_context(
    state: dict,
    my_team: str,
    my_xi: pd.DataFrame,
    my_bench: pd.DataFrame,
    my_form: str,
    my_pts: float,
    mc: dict,
    ws: dict,
    tf: dict,
    action_plan: dict,
    matchday_recap_text: str = "",
) -> str:
    """Builds a compact, hallucination-proof live data snapshot for the Gemini AI Coach."""
    next_gw = state["next_gw"]
    gws_4 = state["gws_4"]
    lines = [
        f"TEAM: {my_team} | UPCOMING GAMEWEEK: GW {next_gw} | FORMAT: {'H2H' if state['scoring_mode'] == 'h' else 'Classic (Total Points)'}",
        f"LEAGUE TEAMS: {', '.join(state['league_teams'])}",
        f"4-GW POWER RANK: #{action_plan['my_4gw_rank']} of {action_plan['n_teams']} (Gap vs #1: {action_plan['gap_to_leader_4gw']:+.1f} pts)",
        f"GW {next_gw} OPTIMAL XI: {my_pts:.2f} pts ({my_form}) | MC Top-Score%: {mc['my_top_score_pct']:.1f}% | Floor(P10): {mc['my_floor']:.1f} | Ceil(P90): {mc['my_ceil']:.1f}",
        f"ACTIVE WAIVER MODE: {ws.get('waiver_mode_label', 'Hybrid')} | WAIVER PICK: #{ws['my_pick_num']} | LOCKED FAs HIDDEN: {ws.get('hide_locked', True)}",
        f"ODDS ANCHOR: {state['odds_status']} | ONLINE BUZZ: {state.get('buzz_status', 'Off')}",
        "",
        f"=== STARTING XI (GW {next_gw}) ===",
    ]
    for _, r in my_xi.iterrows():
        bz = f" | Buzz: {r['Buzz_Tag']} ({r['Buzz_Nudge_%']:+.1f}%)" if r.get("Buzz_Tag") else ""
        sp = f" | {r['Set_Pieces']}" if r.get("Set_Pieces") else ""
        lines.append(
            f"- {r['web_name']} ({r['Pos']}, {r['Team']}, status={r['status']}, EstMins={r['Exp_Mins_GW1']:.0f}, "
            f"GW{next_gw}={r['GW1_Proj']:.2f}, 4GW={r['Proj_4GW']:.1f}, ROS={r['ROS_Val']:.2f}{sp}{bz})"
        )

    lines.append("\n=== BENCH (AUTO-SUB ORDER) ===")
    for _, r in my_bench.iterrows():
        lines.append(
            f"- {r['web_name']} ({r['Pos']}, {r['Team']}, status={r['status']}, Return={r['Return_Est']}, "
            f"GW{next_gw}={r['GW1_Proj']:.2f}, 4GW={r['Proj_4GW']:.1f}, ROS={r['ROS_Val']:.2f})"
        )

    if not action_plan["injury_watch_df"].empty:
        lines.append("\n=== INJURY & RETURN WATCH ===")
        for _, r in action_plan["injury_watch_df"].iterrows():
            lines.append(
                f"- {r['Player']} ({r['Pos']}, {r['Team']}): {r['Return_Est']} | ROS={r['When_Fit_ROS']:.2f} | "
                f"News: {r['News']} | Model Advice: {r['Recommendation']}"
            )

    lines.append(f"\n=== TOP WAIVER TARGETS (GW {gws_4[0]}-{gws_4[-1]}) ===")
    if ws.get("best_2move"):
        b2 = ws["best_2move"]
        lines.append(
            f"BEST 2-MOVE SEQUENCE: #1 Add {b2['claim_1']['Add_FA']} (Drop {b2['claim_1']['Drop']}) -> "
            f"#2 Add {b2['claim_2']['Add_FA']} (Drop {b2['claim_2']['Drop']}) | "
            f"GW{next_gw}: {b2['combined_gw1_gain']:+.2f}, 4GW: {b2['combined_4gw_gain']:+.2f}, ROS: {b2['combined_ros_delta']:+.2f}"
        )
    if not ws["priority_df"].empty:
        lines.append("OVERALL TOP WAIVERS:")
        for _, r in ws["priority_df"].head(6).iterrows():
            lines.append(
                f"- [{r['Pos']}] Add {r['Add_FA']} / Drop {r['Drop']} | Score={r['Net_Score']:.2f}, "
                f"GW{next_gw}={r['GW1_XI_Gain']:+.2f}, Hybrid={r['Hybrid_XI_Gain']:+.2f}, 4GW={r['4GW_XI_Gain']:+.2f}, "
                f"ROS={r['ROS_Delta']:+.2f} | {r['Rival_Demand']} | {r['Claim_Priority']}"
            )
    else:
        lines.append("- No free agents beat current roster under active Drop Guard.")

    by_pos_w = ws.get("priority_by_pos", {})
    if any((not df_p.empty) for df_p in by_pos_w.values()):
        lines.append("\n=== TOP WAIVER TARGETS BY POSITION (FWD / MID / DEF / GKP) ===")
        for pos_k in ("FWD", "MID", "DEF", "GKP"):
            df_p = by_pos_w.get(pos_k, pd.DataFrame())
            if not df_p.empty:
                lines.append(f"[{pos_k}]:")
                for _, r in df_p.head(4).iterrows():
                    lines.append(
                        f"  - Add {r['Add_FA']} / Drop {r['Drop']} | Score={r['Net_Score']:.2f}, "
                        f"GW{next_gw}={r['GW1_XI_Gain']:+.2f}, Hybrid={r['Hybrid_XI_Gain']:+.2f}, 4GW={r['4GW_XI_Gain']:+.2f}, "
                        f"ROS={r['ROS_Delta']:+.2f} | {r['Rival_Demand']} | {r['Claim_Priority']}"
                    )

    lines.append("\n=== TOP TRADE TARGETS ===")
    shown_tr = 0
    for lbl, df_tr in [("WIN-WIN 2v2", tf["win_win"]), ("2v2", tf["trades_2v2"]), ("1v1", tf["trades_1v1"])]:
        if not df_tr.empty and shown_tr < 5:
            for _, r in df_tr.head(2).iterrows():
                lines.append(
                    f"- [{lbl} vs {r['Rival']}] Give {r['You_Give']} -> Get {r['You_Get']} | "
                    f"Your 4GW XI: {r['Your_4GW_XI_Gain']:+.2f}, Rival 4GW XI: {r['Rival_4GW_XI_Gain']:+.2f}, "
                    f"ROS: {r['ROS_Delta']:+.2f}, Rival Form Pitch: {r['Rival_Form_Gain']:+.1f}"
                )
                shown_tr += 1

    df_all = state["df"]
    if "Buzz_Mentions" in df_all.columns:
        bz_sq = df_all[(df_all["Owner Name"] == my_team) & (df_all["Buzz_Mentions"] > 0)].head(6)
        if not bz_sq.empty:
            lines.append("\n=== ONLINE NEWS & BUZZ (YOUR SQUAD) ===")
            for _, r in bz_sq.iterrows():
                lines.append(f"- {r['web_name']}: {r['Buzz_Tag']} ({r['Buzz_Nudge_%']:+.1f}%) — {r['Buzz_Headline']}")

    feed_df = state.get("buzz_feed_df", pd.DataFrame())
    if not feed_df.empty:
        lines.append("\n=== LATEST PREMIER LEAGUE & FPL HEADLINES (FOR CONTEXTUAL NUANCE) ===")
        for _, r in feed_df.head(14).iterrows():
            lines.append(f"- [{r['Source']}] ({r['Players']}) {r['Headline']}")

    # Full League Rosters (all rival teams) in compact CSV-style rows
    rivals = [t for t in state["league_teams"] if t != my_team]
    if rivals:
        lines.append("\n=== ALL RIVAL ROSTERS (Owner|Player|Pos|Team|Status|GW1|4GW|ROS|VORP) ===")
        for riv in rivals:
            r_df = df_all[df_all["Owner Name"] == riv].sort_values(["Pos", "Proj_4GW"], ascending=[True, False])
            for _, r in r_df.iterrows():
                ret_s = f"({r['Return_Est']})" if r["status"] != "a" else ""
                lines.append(
                    f"{riv}|{r['web_name']}|{r['Pos']}|{r['Team']}|{r['status']}{ret_s}|"
                    f"{r['GW1_Proj']:.1f}|{r['Proj_4GW']:.1f}|{r['ROS_Val']:.2f}|{r['VORP']:+.2f}"
                )

    # Full Active Free Agent Pool (all FAs with minutes or 6-GW projection)
    fa_pool = df_all[
        (df_all["Owner Name"] == "Free Agent")
        & ((df_all["minutes"] >= 45) | (df_all["Proj_6GW"] >= 1.0) | (df_all["ROS_Val"] >= 2.0))
    ].sort_values(["Pos", "Proj_4GW"], ascending=[True, False]).head(280)

    if not fa_pool.empty:
        lines.append("\n=== FULL ACTIVE FREE AGENT POOL (Player|Pos|Team|Status|Lock|GW1|4GW|ROS|VORP) ===")
        for _, r in fa_pool.iterrows():
            lk = "LOCKED" if r.get("Is_Locked", False) else "FA"
            ret_s = f"({r['Return_Est']})" if r["status"] != "a" else ""
            lines.append(
                f"{r['web_name']}|{r['Pos']}|{r['Team']}|{r['status']}{ret_s}|{lk}|"
                f"{r['GW1_Proj']:.1f}|{r['Proj_4GW']:.1f}|{r['ROS_Val']:.2f}|{r['VORP']:+.2f}"
            )

    if matchday_recap_text:
        lines.append("\n" + matchday_recap_text)

    return "\n".join(lines)




def _extract_paragraphs_from_html(raw_html: str, max_chars: int = 1100) -> str:
    """Extracts clean article body paragraphs from HTML without external dependencies."""
    if not raw_html:
        return ""
    cleaned = re.sub(r"<(script|style|noscript|header|footer|nav|aside|svg)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    paras = re.findall(r"<p[^>]*>(.*?)</p>", cleaned, flags=re.IGNORECASE | re.DOTALL)
    skip_phrases = (
        "cookie", "privacy policy", "subscribe", "sign in", "log in", "terms of use",
        "all rights reserved", "javascript", "accept all", "advertisement",
    )
    out = []
    total = 0
    for p in paras:
        txt = html.unescape(re.sub(r"<[^>]+>", " ", p))
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) < 45:
            continue
        low = txt.lower()
        if any(sp in low for sp in skip_phrases):
            continue
        out.append(txt)
        total += len(txt)
        if total >= max_chars:
            break
    return " ".join(out)[:max_chars]


def _unwrap_bing_url(url: str) -> str:
    """Extracts the real publisher URL from Bing News RSS redirect links."""
    if not url:
        return ""
    if "bing.com/news/apiclick" in url:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        real = qs.get("url", [""])[0]
        if real:
            return real
    return url


def _fetch_article_body(url: str, max_chars: int = 1100, timeout: int = 5) -> str:
    """Downloads a direct news article URL and extracts its readable body paragraphs."""
    real_url = _unwrap_bing_url(url)
    if not real_url or "news.google.com" in real_url:
        return ""
    try:
        resp = requests.get(
            real_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept-Language": "en-GB,en;q=0.9",
            },
            timeout=timeout,
            allow_redirects=True,
        )
        if resp.status_code != 200 or "text/html" not in resp.headers.get("Content-Type", "").lower():
            return ""
        return _extract_paragraphs_from_html(resp.text, max_chars=max_chars)
    except Exception:
        return ""


def fetch_live_google_news_rss(
    queries: list[str],
    max_per_query: int = 2,
    timeout: int = 6,
    max_articles_to_read: int = 7,
) -> tuple[str, list[str]]:
    """
    Free, card-free live web article reader.
    Uses Bing News RSS (which exposes direct publisher URLs) + Google News RSS fallback,
    then downloads and reads the actual article body paragraphs in parallel so Gemini
    gets full press-conference quotes, injury details, and tactical context ($0 / no 429).
    """
    clean_qs = [q.strip() for q in queries if q and q.strip()][:14]
    if not clean_qs:
        return "", []

    def _search_one(q: str) -> list[dict]:
        found = []
        # 1. Bing News RSS gives direct publisher URLs so we can read full article bodies
        bing_url = f"https://www.bing.com/news/search?q={urllib.parse.quote(q)}&format=rss&mkt=en-GB"
        try:
            resp = requests.get(bing_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item")[:max_per_query]:
                    title = (item.findtext("title") or "").strip()
                    desc = html.unescape(re.sub(r"<[^>]+>", " ", (item.findtext("description") or ""))).strip()
                    pub = (item.findtext("pubDate") or "").strip()[:16]
                    link = _unwrap_bing_url((item.findtext("link") or "").strip())
                    if title:
                        found.append({"title": title, "desc": desc, "pub": pub, "link": link})
        except Exception:
            pass

        # 2. Fallback to Google News RSS if Bing returned nothing for this query
        if not found:
            g_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-GB&gl=GB&ceid=GB:en"
            try:
                resp = requests.get(g_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.content)
                    for item in root.findall(".//item")[:max_per_query]:
                        title = (item.findtext("title") or "").strip()
                        pub = (item.findtext("pubDate") or "").strip()[:16]
                        link = (item.findtext("link") or "").strip()
                        if title:
                            found.append({"title": title, "desc": "", "pub": pub, "link": link})
            except Exception:
                pass
        return found

    candidates: list[dict] = []
    seen_t = set()
    with ThreadPoolExecutor(max_workers=5) as ex:
        for res_list in ex.map(_search_one, clean_qs):
            for it in res_list:
                key = it["title"].lower()[:70]
                if key not in seen_t:
                    seen_t.add(key)
                    candidates.append(it)

    if not candidates:
        return "", []

    # Read full article bodies in parallel for the top matched articles
    to_read = candidates[:max_articles_to_read]
    with ThreadPoolExecutor(max_workers=6) as ex:
        bodies = list(ex.map(lambda it: _fetch_article_body(it["link"], max_chars=1000), to_read))

    blocks: list[str] = []
    src_links: list[str] = []
    seen_u = set()

    for it, body in zip(to_read, bodies):
        snippet = body if body else it["desc"]
        if snippet:
            blocks.append(f"ARTICLE [{it['pub']}]: {it['title']}\nCONTENT: {snippet}")
        else:
            blocks.append(f"HEADLINE [{it['pub']}]: {it['title']}")
        if it["link"] and it["link"] not in seen_u and len(src_links) < 5:
            seen_u.add(it["link"])
            short_t = it["title"].split(" - ")[0][:55]
            src_links.append(f"[{short_t}]({it['link']})")

    # Add remaining headlines briefly if any
    for it in candidates[max_articles_to_read:max_articles_to_read + 6]:
        blocks.append(f"HEADLINE [{it['pub']}]: {it['title']}")

    return "\n=== LIVE WEB ARTICLES READ (FULL EXCERPTS) ===\n" + "\n\n".join(blocks), src_links




def extract_latest_gw_box_scores(state: dict) -> tuple[int, list[dict]]:
    """
    Extracts structured box scores (scorelines, goalscorers, assists, bonus, red cards)
    for all finished matches in the most recently played Gameweek from state["fixtures_df"].
    """
    fix_df = state.get("fixtures_df", pd.DataFrame())
    teams_df = state.get("teams_df", pd.DataFrame())
    df_all = state.get("df", pd.DataFrame())

    if fix_df.empty or "finished" not in fix_df.columns:
        return 0, []

    is_done = fix_df["finished"] == True
    if "finished_provisional" in fix_df.columns:
        is_done = is_done | (fix_df["finished_provisional"] == True)
    if all(c in fix_df.columns for c in ("started", "minutes", "team_h_score", "team_a_score")):
        is_done = is_done | (
            (fix_df["started"] == True)
            & (pd.to_numeric(fix_df["minutes"], errors="coerce").fillna(0) >= 90)
            & fix_df["team_h_score"].notna()
            & fix_df["team_a_score"].notna()
        )

    fin = fix_df[is_done & (fix_df["event"].notna())].copy()
    if fin.empty:
        return 0, []

    latest_gw = int(fin["event"].max())
    gw_fin = fin[fin["event"] == latest_gw].copy()

    id_to_team = teams_df.set_index("id")["name"].to_dict() if not teams_df.empty else {}
    id_to_short = teams_df.set_index("id")["short_name"].to_dict() if not teams_df.empty else {}
    pid_to_name = df_all.set_index("id")["web_name"].to_dict() if not df_all.empty else {}

    def _fmt_stat_list(items: list) -> str:
        parts = []
        for it in (items or []):
            el = it.get("element")
            val = int(it.get("value", 0) or 0)
            nm = pid_to_name.get(int(el), f"#{el}") if el is not None else "?"
            parts.append(f"{nm}({val})" if val > 1 else nm)
        return ", ".join(parts)

    matches: list[dict] = []
    for _, r in gw_fin.iterrows():
        th, ta = int(r["team_h"]), int(r["team_a"])
        h_name = str(id_to_team.get(th, th))
        a_name = str(id_to_team.get(ta, ta))
        h_short = str(id_to_short.get(th, h_name[:3].upper()))
        a_short = str(id_to_short.get(ta, a_name[:3].upper()))
        hs = int(r.get("team_h_score", 0) or 0)
        as_ = int(r.get("team_a_score", 0) or 0)

        stats_list = r.get("stats") if isinstance(r.get("stats"), list) else []
        stat_map = {s.get("identifier"): s for s in stats_list if isinstance(s, dict)}

        goals_h = _fmt_stat_list(stat_map.get("goals_scored", {}).get("h", []))
        goals_a = _fmt_stat_list(stat_map.get("goals_scored", {}).get("a", []))
        assists_h = _fmt_stat_list(stat_map.get("assists", {}).get("h", []))
        assists_a = _fmt_stat_list(stat_map.get("assists", {}).get("a", []))
        reds_h = _fmt_stat_list(stat_map.get("red_cards", {}).get("h", []))
        reds_a = _fmt_stat_list(stat_map.get("red_cards", {}).get("a", []))

        bonus_entries = []
        for side in ("h", "a"):
            for it in stat_map.get("bonus", {}).get(side, []):
                el = it.get("element")
                val = int(it.get("value", 0) or 0)
                if el is not None and val > 0:
                    bonus_entries.append((val, pid_to_name.get(int(el), f"#{el}")))
        bonus_entries.sort(reverse=True)
        bonus_str = ", ".join([f"{nm}({v})" for v, nm in bonus_entries[:3]])

        matches.append({
            "gw": latest_gw,
            "home": h_name,
            "away": a_name,
            "h_short": h_short,
            "a_short": a_short,
            "score": f"{hs}-{as_}",
            "goals_h": goals_h,
            "goals_a": goals_a,
            "assists_h": assists_h,
            "assists_a": assists_a,
            "reds": ", ".join([x for x in (reds_h, reds_a) if x]),
            "bonus": bonus_str or ("Pending" if not bool(r.get("finished", False)) else ""),
        })

    return latest_gw, matches


@st.cache_data(ttl=3600, show_spinner=False)
def load_cached_matchday_recap(
    latest_gw: int,
    matches_json: str,
    enable_web_read: bool = True,
) -> tuple[str, list[dict]]:
    """
    Cached 1-hour Full-GW Matchday Recap:
    Combines FPL box scores with parallel Bing/Google News match report excerpts
    for every finished Premier League game in the latest Gameweek (~2-3s once, then instant).
    """
    matches = json.loads(matches_json) if matches_json else []
    if not matches:
        return "", []

    def _fetch_match_report(m: dict) -> tuple[str, str, str]:
        if not enable_web_read:
            return "", "", ""
        q = f"{m['home']} vs {m['away']} Premier League match report"
        bing_url = f"https://www.bing.com/news/search?q={urllib.parse.quote(q)}&format=rss&mkt=en-GB"
        title, desc, link = "", "", ""
        try:
            resp = requests.get(bing_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                item = root.find(".//item")
                if item is not None:
                    title = (item.findtext("title") or "").strip()
                    desc = html.unescape(re.sub(r"<[^>]+>", " ", (item.findtext("description") or ""))).strip()
                    link = _unwrap_bing_url((item.findtext("link") or "").strip())
        except Exception:
            pass

        if not title:
            g_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-GB&gl=GB&ceid=GB:en"
            try:
                resp = requests.get(g_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.content)
                    item = root.find(".//item")
                    if item is not None:
                        title = (item.findtext("title") or "").strip()
                        link = (item.findtext("link") or "").strip()
            except Exception:
                pass

        body = _fetch_article_body(link, max_chars=520, timeout=4) if link else ""
        excerpt = body if body else desc[:420]
        return title, excerpt, link

    with ThreadPoolExecutor(max_workers=6) as ex:
        reports = list(ex.map(_fetch_match_report, matches))

    ai_lines = [f"=== FULL GW {latest_gw} PREMIER LEAGUE MATCHDAY RECAP ({len(matches)} FINISHED GAMES) ==="]
    ui_rows: list[dict] = []

    for m, (r_title, r_excerpt, r_link) in zip(matches, reports):
        g_parts = []
        if m["goals_h"]:
            g_parts.append(f"{m['h_short']}: {m['goals_h']}")
        if m["goals_a"]:
            g_parts.append(f"{m['a_short']}: {m['goals_a']}")
        goals_txt = " | ".join(g_parts) if g_parts else "No goals"

        a_parts = []
        if m["assists_h"]:
            a_parts.append(f"{m['h_short']}: {m['assists_h']}")
        if m["assists_a"]:
            a_parts.append(f"{m['a_short']}: {m['assists_a']}")
        assists_txt = " | ".join(a_parts) if a_parts else "-"

        line = f"- {m['home']} {m['score']} {m['away']} | Goals: {goals_txt}"
        if assists_txt != "-":
            line += f" | Assists: {assists_txt}"
        if m["bonus"]:
            line += f" | Bonus: {m['bonus']}"
        if m["reds"]:
            line += f" | Red Cards: {m['reds']}"
        ai_lines.append(line)
        if r_excerpt:
            ai_lines.append(f"  Report: {r_excerpt[:450]}")

        ui_rows.append({
            "Match": f"{m['home']} {m['score']} {m['away']}",
            "Goals": goals_txt,
            "Assists": assists_txt,
            "Bonus": m["bonus"] or "-",
            "Red Cards": m["reds"] or "-",
            "Report Headline": r_title or "Box score only",
            "Recap Excerpt": r_excerpt or "",
            "Link": r_link or "",
        })

    return "\n".join(ai_lines), ui_rows


def _extract_news_queries_from_chat(state: dict, my_team: str, messages: list[dict]) -> list[str]:
    """Builds targeted Google News RSS queries for players mentioned in the latest user message (or key squad players)."""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = str(m.get("content", "") or "").lower()
            break

    df = state["df"]
    queries: list[str] = []

    # 1. Any player explicitly named in the user's question
    if last_user:
        for _, r in df.iterrows():
            wn = str(r.get("web_name", "") or "").strip()
            if len(wn) >= 4 and wn.lower() in last_user:
                queries.append(f"{wn} {r['Team']} Premier League")
                if len(queries) >= 5:
                    break

    # 2. If no specific player was named, pull news for flagged/key squad players
    if not queries:
        my_sq = df[df["Owner Name"] == my_team]
        flagged = my_sq[my_sq["status"].isin(["i", "d", "s"])].sort_values("ROS_Val", ascending=False).head(3)
        for _, r in flagged.iterrows():
            queries.append(f"{r['web_name']} {r['Team']} injury OR news Premier League")
        top_att = my_sq[my_sq["Pos"].isin(["FWD", "MID"])].sort_values("Proj_4GW", ascending=False).head(3)
        for _, r in top_att.iterrows():
            queries.append(f"{r['web_name']} {r['Team']} Premier League")

    return list(dict.fromkeys(queries))[:6]


AI_COACH_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]


def call_gemini_coach(
    api_key: str,
    model_name: str,
    context_text: str,
    messages: list[dict],
    use_web_search: bool = True,
    manager_notes: str = "",
    state: dict | None = None,
    my_team: str = "",
) -> str:
    """Calls Google Gemini via google-genai SDK with Skeptical Scout reasoning, Live Google Search & auto-fallback."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "⚠️ `google-genai` is not installed yet. Add `google-genai` to your `requirements.txt` and reboot the app."

    notes_block = (
        f"\n\nMANAGER PHILOSOPHY & PERSONAL INSTINCTS (ALWAYS RESPECT THESE):\n{manager_notes.strip()}"
        if manager_notes and manager_notes.strip()
        else ""
    )

    system_instruction = (
        "You are a sharp, human-first FPL Draft co-manager and football scout for a 4-team Premier League Draft league. "
        "You have the user's quantitative engine projections, Monte Carlo odds, full league rosters, and active Free Agent pool below — "
        "treat those numbers as your STARTING POINT, NOT gospel.\n\n"
        "HOW TO THINK DEEPER THAN THE NUMBERS:\n"
        "1. Challenge the model's blind spots: call out when a projection is distorted by small-sample noise, a returning star's artificially low rolling minutes, "
        "a new-manager bounce, a tactical position shift (e.g., playing out of position / false 9), cup rotation vs. being dropped, or a fixture-proof premium in a cold streak.\n"
        "2. Use Live Google Search (when enabled) to verify the latest press-conference quotes, injury timelines, predicted lineups, and transfer news before finalizing advice.\n"
        "3. Separate 'What the Model Says' from 'What a Human Scout Sees' whenever they disagree — and give a clear, decisive recommendation.\n"
        "4. STRICT AVAILABILITY RULE: You have ALL 4 league rosters and the FULL active Free Agent pool below. Only recommend Free Agents or trades that actually exist in the provided league data (never invent availability, and flag if a Free Agent is marked LOCKED).\n"
        "5. Be direct, conversational, and practical — cite exact projections AND real-world football context."
        + notes_block
        + "\n\n"
        + context_text
    )

    live_news_block = ""
    src_links: list[str] = []
    if use_web_search and state is not None and my_team:
        qs = _extract_news_queries_from_chat(state, my_team, messages)
        live_news_block, src_links = fetch_live_google_news_rss(qs, max_per_query=3)
        if live_news_block:
            system_instruction += "\n" + live_news_block

    models_to_try = [model_name] + [m for m in AI_COACH_MODELS if m != model_name]
    client = genai.Client(api_key=api_key.strip())
    formatted_contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages
    ]

    last_exc = None
    for idx, m_name in enumerate(models_to_try):
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=formatted_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.45,
                ),
            )
            txt = resp.text or "No response returned from Gemini."
            if src_links:
                txt += "\n\n**🌐 Live Articles Read:** " + " • ".join(src_links)
            if idx > 0:
                txt += f"\n\n*(Auto-switched to `{m_name}` due to temporary high demand on `{model_name}`.)*"
            return txt
        except Exception as exc:
            last_exc = exc
            err_s = str(exc).upper()
            is_retryable = any(k in err_s for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "OVERLOADED", "NOT_FOUND", "404"))
            if not is_retryable:
                return f"⚠️ Gemini API error: `{exc}`"

    return f"⚠️ Gemini API error: `{last_exc}`"




def run_ai_scout_sync(
    api_key: str,
    model_name: str,
    state: dict,
    my_team: str,
    ws: dict,
    use_web_search: bool = True,
    manager_notes: str = "",
    matchday_recap_text: str = "",
) -> tuple[list[dict], list[str], str]:
    """
    Uses Gemini (+ Live Google Search) to scan the user's squad and top Free Agents for
    breaking injuries, role/minutes shifts, or momentum the raw math is lagging behind,
    returning validated override suggestions ready for 1-click application.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return [], [], "`google-genai` is not installed. Add `google-genai` to `requirements.txt` and reboot."

    df = state["df"]
    next_gw = state["next_gw"]
    my_sq = df[df["Owner Name"] == my_team].sort_values(["Pos", "Proj_4GW"], ascending=[True, False])
    rival_sq = df[(df["Owner Name"] != my_team) & (df["Owner Name"] != "Free Agent")].sort_values(
        ["Owner Name", "Pos", "Proj_4GW"], ascending=[True, True, False]
    )

    # Gather Top 5 Free Agents for EVERY position (GKP, DEF, MID, FWD = 20 FAs total)
    fa_ids: list[int] = []
    by_pos = ws.get("priority_by_pos", {})
    all_fas = df[df["Owner Name"] == "Free Agent"].copy()
    if ws.get("hide_locked", True) and "Is_Locked" in all_fas.columns:
        all_fas = all_fas[~all_fas["Is_Locked"]]

    for pos_k in ("FWD", "MID", "DEF", "GKP"):
        pos_ids: list[int] = []
        df_p = by_pos.get(pos_k, pd.DataFrame())
        if not df_p.empty and "Add_ID" in df_p.columns:
            for x in df_p["Add_ID"].tolist():
                ix = int(x)
                if ix not in pos_ids:
                    pos_ids.append(ix)
                if len(pos_ids) >= 5:
                    break
        if len(pos_ids) < 5:
            extra_pos = all_fas[all_fas["Pos"] == pos_k].sort_values("Proj_4GW", ascending=False)
            for x in extra_pos["id"].tolist():
                ix = int(x)
                if ix not in pos_ids:
                    pos_ids.append(ix)
                if len(pos_ids) >= 5:
                    break
        fa_ids.extend(pos_ids[:5])

    fa_ids = list(dict.fromkeys(fa_ids))
    fa_df = df[df["id"].isin(fa_ids)].sort_values(["Pos", "Proj_4GW"], ascending=[True, False])

    cand_lines = [f"UPCOMING GAMEWEEK: GW {next_gw}", "", "=== MY SQUAD (ID|Name|Pos|Team|Status|AutoMins|AutoReturn|GW1|4GW) ==="]
    valid_ids = set()
    for _, r in my_sq.iterrows():
        pid = int(r["id"])
        valid_ids.add(pid)
        cand_lines.append(
            f"{pid}|{r['web_name']}|{r['Pos']}|{r['Team']}|{r['status']}|{r['Exp_Mins_GW1']:.0f}|"
            f"{r['Return_Est']}|{r['GW1_Proj']:.2f}|{r['Proj_4GW']:.1f}|News:{str(r.get('news', '') or '')[:70]}"
        )

    cand_lines.append("\n=== ALL RIVAL ROSTERS (ID|Owner|Name|Pos|Team|Status|AutoMins|AutoReturn|GW1|4GW) ===")
    for _, r in rival_sq.iterrows():
        pid = int(r["id"])
        valid_ids.add(pid)
        nw = f"|News:{str(r.get('news', '') or '')[:55]}" if str(r.get("news", "") or "").strip() else ""
        cand_lines.append(
            f"{pid}|{r['Owner Name']}|{r['web_name']}|{r['Pos']}|{r['Team']}|{r['status']}|{r['Exp_Mins_GW1']:.0f}|"
            f"{r['Return_Est']}|{r['GW1_Proj']:.2f}|{r['Proj_4GW']:.1f}{nw}"
        )

    cand_lines.append("\n=== TOP FREE AGENTS — ALL POSITIONS (GKP/DEF/MID/FWD) (ID|Name|Pos|Team|Status|AutoMins|AutoReturn|GW1|4GW) ===")
    for _, r in fa_df.iterrows():
        pid = int(r["id"])
        valid_ids.add(pid)
        nw = f"|News:{str(r.get('news', '') or '')[:55]}" if str(r.get("news", "") or "").strip() else ""
        cand_lines.append(
            f"{pid}|{r['web_name']}|{r['Pos']}|{r['Team']}|{r['status']}|{r['Exp_Mins_GW1']:.0f}|"
            f"{r['Return_Est']}|{r['GW1_Proj']:.2f}|{r['Proj_4GW']:.1f}{nw}"
        )

    notes_str = f"\nManager Strategy Notes: {manager_notes.strip()}" if manager_notes and manager_notes.strip() else ""
    # Highlight which squad players the raw waiver math currently wants to drop
    drop_cand_names = []
    if not ws.get("priority_df", pd.DataFrame()).empty and "Drop_ID" in ws["priority_df"].columns:
        for did in ws["priority_df"]["Drop_ID"].head(5).tolist():
            nm = state["p_meta"].get(int(did), {}).get("web_name")
            if nm and nm not in drop_cand_names:
                drop_cand_names.append(nm)
    drop_note = (
        f"\nCURRENT WAIVER DROP CANDIDATES (verify closely if the math is wrong to cut them): {', '.join(drop_cand_names)}"
        if drop_cand_names
        else ""
    )

    prompt = (
        f"You are a league-wide FPL Draft scout updating a quantitative projection engine for GW {next_gw}. "
        "Read the live web articles and GW matchday recap below for the latest Premier League injury news, press-conference quotes, recent starting XIs, "
        "tactical position shifts, and momentum across MY SQUAD (15 players), ALL RIVAL ROSTERS (45 players), and TOP FREE AGENTS across all 4 positions (GKP/DEF/MID/FWD).\n"
        "1. MY SQUAD: You MUST return an entry for ALL 15 players in MY SQUAD. For squad players already aligned with reality, set xmins=null, return_gw=null, eye_pct=0, protect=false, and a brief 1-sentence confirmation.\n"
        "2. FREE AGENTS (ALL POSITIONS) & RIVAL ROSTERS: Return up to 20 standout Free Agents (GKP, DEF, MID, or FWD) and Rival players whose AutoMins, AutoReturn, or trailing projection is genuinely lagging behind real-world football reality (only include players with a real shift, so Waivers and Trades recalculate accurately).\n"
        "3. For any CURRENT WAIVER DROP CANDIDATE on MY SQUAD who is actually gaining momentum, playing 90 mins, or starting in a new role, set protect=true.\n"
        "Return ONLY a valid JSON array (no markdown prose before or after) where each object has:\n"
        '  {"id": <int exact ID from list>, "web_name": "<name>", "xmins": <int 0-90 or null>, "return_gw": <int >= ' + str(next_gw) + ' or 99 for long-term out, or null>, "eye_pct": <number between -15 and 15>, "protect": <true or false>, "reason": "<1 concise sentence citing real-world football context>"}\n'
        "Rules: Include ALL 15 squad IDs + ONLY changed Rival/FA IDs. Only use IDs from the lists below. Keep eye_pct between -15 and +15. Set protect=true ONLY for MY SQUAD players. Use null for xmins or return_gw if no change is needed."
        + drop_note
        + notes_str
        + "\n\n"
        + "\n".join(cand_lines)
    )

    # Pull live news articles prioritizing: (1) Waiver drop candidates, (2) Flagged/injured players, (3) Remaining squad players & top FAs
    src_links: list[str] = []
    if use_web_search:
        scout_qs = []
        # 1. Waiver drop candidates first (so players like Rashford are ALWAYS checked!)
        if not ws.get("priority_df", pd.DataFrame()).empty and "Drop_ID" in ws["priority_df"].columns:
            for did in ws["priority_df"]["Drop_ID"].head(4).tolist():
                meta_d = state["p_meta"].get(int(did))
                if meta_d:
                    scout_qs.append(f"{meta_d['web_name']} {meta_d['Team']} Premier League")
        # 2. Flagged/injured squad players + top injured rival stars
        for _, r in my_sq[my_sq["status"].isin(["i", "d", "s"])].head(3).iterrows():
            scout_qs.append(f"{r['web_name']} {r['Team']} injury OR news Premier League")
        for _, r in rival_sq[rival_sq["status"].isin(["i", "d", "s"])].sort_values("ROS_Val", ascending=False).head(2).iterrows():
            scout_qs.append(f"{r['web_name']} {r['Team']} injury OR news Premier League")
        # 3. Lowest-projected fit outfielders on my squad
        fit_out = my_sq[(my_sq["status"] == "a") & (my_sq["Pos"] != "GKP")]
        for _, r in fit_out.sort_values("Proj_4GW", ascending=True).head(2).iterrows():
            scout_qs.append(f"{r['web_name']} {r['Team']} Premier League")
        # 4. Top Free Agent for EACH position (FWD, MID, DEF, GKP)
        for pos_k in ("FWD", "MID", "DEF", "GKP"):
            top_p = fa_df[fa_df["Pos"] == pos_k].head(1)
            for _, r in top_p.iterrows():
                scout_qs.append(f"{r['web_name']} {r['Team']} Premier League")

        news_block, src_links = fetch_live_google_news_rss(
            list(dict.fromkeys(scout_qs))[:14],
            max_per_query=2,
            max_articles_to_read=10,
        )
        if news_block:
            prompt += "\n" + news_block
    if matchday_recap_text:
        prompt += "\n" + matchday_recap_text

    models_to_try = [model_name] + [m for m in AI_COACH_MODELS if m != model_name]
    client = genai.Client(api_key=api_key.strip())
    last_exc = None

    for m_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            raw_txt = (resp.text or "").strip()

            m_arr = re.search(r"\[.*\]", raw_txt, re.DOTALL)
            if not m_arr:
                return [], src_links, "AI Scout returned no structured adjustments — your current projections look aligned with live news."
            parsed = json.loads(m_arr.group(0))
            if not isinstance(parsed, list):
                return [], src_links, "AI Scout returned an unexpected format. Try running again."

            cleaned: list[dict] = []
            seen_p = set()
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                try:
                    pid = int(item.get("id"))
                except Exception:
                    continue
                if pid not in valid_ids or pid in seen_p:
                    continue
                seen_p.add(pid)
                xm = item.get("xmins")
                xm_v = float(np.clip(float(xm), 0.0, 90.0)) if xm is not None and str(xm).strip() != "" else None
                rgw = item.get("return_gw")
                rgw_v = int(np.clip(int(rgw), next_gw, 99)) if rgw is not None and str(rgw).strip() != "" else None
                eye = item.get("eye_pct", 0.0)
                eye_v = float(np.clip(float(eye or 0.0), -15.0, 15.0))
                prot_v = bool(item.get("protect", False))
                reason = str(item.get("reason", "") or "").strip()
                meta = state["p_meta"].get(pid, {})
                is_mine = meta.get("Owner") == my_team
                has_change = (xm_v is not None) or (rgw_v is not None) or (abs(eye_v) >= 0.5) or (prot_v and is_mine)
                if (not is_mine) and (not has_change):
                    continue
                if not is_mine:
                    prot_v = False
                owner_lbl = "My Squad" if is_mine else str(meta.get("Owner", "Free Agent"))
                cleaned.append({
                    "id": pid,
                    "Owner": owner_lbl,
                    "web_name": meta.get("web_name", str(item.get("web_name", ""))),
                    "Pos": meta.get("Pos", ""),
                    "Team": meta.get("Team", ""),
                    "xmins": xm_v,
                    "return_gw": rgw_v,
                    "eye_pct": eye_v,
                    "protect": prot_v,
                    "has_change": has_change,
                    "reason": reason or ("Projection aligned with current news." if not has_change else ""),
                })

            # Guarantee all 15 squad players appear in the table even if the LLM omitted one
            for _, r in my_sq.iterrows():
                pid = int(r["id"])
                if pid not in seen_p:
                    cleaned.append({
                        "id": pid,
                        "Owner": "My Squad",
                        "web_name": str(r["web_name"]),
                        "Pos": str(r["Pos"]),
                        "Team": str(r["Team"]),
                        "xmins": None,
                        "return_gw": None,
                        "eye_pct": 0.0,
                        "protect": False,
                        "has_change": False,
                        "reason": "No change needed — projection aligned with latest data.",
                    })

            # Sort: My Squad updates -> Free Agent updates -> Rival updates -> My Squad no-change
            pos_ord = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
            def _sort_key(x: dict):
                own = x.get("Owner", "")
                chg = bool(x.get("has_change"))
                if own == "My Squad" and chg:
                    grp = 0
                elif own == "Free Agent":
                    grp = 1
                elif own != "My Squad":
                    grp = 2
                else:
                    grp = 3
                return (grp, pos_ord.get(x.get("Pos", ""), 9), x.get("web_name", ""))

            cleaned.sort(key=_sort_key)
            return cleaned, src_links, ""
        except Exception as exc:
            last_exc = exc
            err_s = str(exc).upper()
            is_retryable = any(k in err_s for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "OVERLOADED", "NOT_FOUND", "404"))
            if not is_retryable:
                return [], src_links, f"Gemini API error: `{exc}`"

    return [], src_links, f"Gemini API error: `{last_exc}`"


# =============================================================================
# CACHED DATA LOADER
# =============================================================================
@st.cache_data(ttl=1800, show_spinner="Syncing live FPL Draft, Odds & Online News/Buzz...")
def load_base_engine_state(league_id: int, odds_api_key: str, market_weight: float):
    return engine.build_engine_state(
        league_id=league_id,
        odds_api_key=odds_api_key.strip() or None,
        market_weight=market_weight,
        enable_buzz=True,
        buzz_weight=0.06,
    )


PERSIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fpl_saved_state.json")


def _load_persisted_state() -> dict:
    """Loads saved overrides, per-team protected players, and AI gameplans from disk."""
    try:
        if os.path.exists(PERSIST_FILE):
            with open(PERSIST_FILE, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            ov_raw = raw.get("user_overrides", {}) or {}
            ov_int = {}
            for k, v in ov_raw.items():
                try:
                    ov_int[int(k)] = v
                except Exception:
                    pass
            return {
                "user_overrides": ov_int,
                "protected_by_team": raw.get("protected_by_team", {}) or {},
                "ai_gameplan_by_team": raw.get("ai_gameplan_by_team", {}) or {},
            }
    except Exception:
        pass
    return {"user_overrides": {}, "protected_by_team": {}, "ai_gameplan_by_team": {}}


def _save_persisted_state() -> None:
    """Auto-saves overrides, per-team protected players, and AI gameplans so they survive refreshes."""
    try:
        payload = {
            "user_overrides": {str(k): v for k, v in st.session_state.get("user_overrides", {}).items()},
            "protected_by_team": st.session_state.get("protected_by_team", {}),
            "ai_gameplan_by_team": st.session_state.get("ai_gameplan_by_team", {}),
        }
        with open(PERSIST_FILE, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    except Exception:
        pass


def _sync_protect_for_team(team_name: str) -> None:
    w_key = f"protect_widget_{team_name}"
    st.session_state["protected_by_team"][team_name] = list(st.session_state.get(w_key, []))
    _save_persisted_state()


if "_persisted_loaded" not in st.session_state:
    _loaded = _load_persisted_state()
    st.session_state["user_overrides"] = _loaded["user_overrides"]
    st.session_state["protected_by_team"] = _loaded["protected_by_team"]
    st.session_state["ai_gameplan_by_team"] = _loaded["ai_gameplan_by_team"]
    st.session_state["_persisted_loaded"] = True

if "user_overrides" not in st.session_state:
    st.session_state["user_overrides"] = {}
if "protected_by_team" not in st.session_state:
    st.session_state["protected_by_team"] = {}
if "ai_gameplan_by_team" not in st.session_state:
    st.session_state["ai_gameplan_by_team"] = {}
if "waiver_mode" not in st.session_state:
    st.session_state["waiver_mode"] = "hybrid"
if "hide_locked" not in st.session_state:
    st.session_state["hide_locked"] = True
if "ai_chat_history" not in st.session_state:
    st.session_state["ai_chat_history"] = []
if "ai_scout_suggestions" not in st.session_state:
    st.session_state["ai_scout_suggestions"] = []
if "ai_scout_sources" not in st.session_state:
    st.session_state["ai_scout_sources"] = []
if "ai_scout_msg" not in st.session_state:
    st.session_state["ai_scout_msg"] = ""


def _set_waiver_mode(new_mode: str) -> None:
    st.session_state["waiver_mode"] = new_mode


# =============================================================================
# SIDEBAR CONTROLS (CLEAN & UNCLUTTERED)
# =============================================================================
with st.sidebar:
    st.title("⚽ FPL Draft Center")
    st.caption(f"v{engine.ENGINE_VERSION} • Auto-updating live projections")

    league_id = int(
        st.number_input(
            "League ID",
            min_value=1,
            value=128714,
            step=1,
            help="Found in your FPL Draft URL: draft.premierleague.com/league/<ID>",
        )
    )

    if st.button("🔄 Refresh Live Data", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.expander("⚙️ Advanced Settings (Odds & Sims)", expanded=False):
        default_odds_key = ""
        try:
            default_odds_key = st.secrets.get("ODDS_API_KEY", "")
        except Exception:
            default_odds_key = ""

        odds_api_key = st.text_input(
            "The Odds API Key (Optional)",
            value=default_odds_key,
            type="password",
            help="Optional live bookmaker odds for GW1. Leave blank to use built-in xG ratings.",
        )

        default_gemini_key = ""
        try:
            default_gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            default_gemini_key = ""

        gemini_api_key = st.text_input(
            "Gemini API Key (AI Coach)",
            value=default_gemini_key,
            type="password",
            help="Free key from aistudio.google.com. Save as GEMINI_API_KEY in Streamlit Secrets for auto-login.",
        )
        gemini_model = st.selectbox(
            "AI Coach Model",
            options=AI_COACH_MODELS,
            index=0,
        )
        enable_ai_web_search = st.toggle(
            "🌐 Enable Live Web Article Reader (Free)",
            value=True,
            help="Lets the AI Coach search live press conferences, injury news, and tactical reports before answering.",
        )
        market_weight = st.slider(
            "Odds Anchor Weight",
            min_value=0.0,
            max_value=1.0,
            value=0.75,
            step=0.05,
        )
        n_sims = st.select_slider(
            "Simulation Runs",
            options=[2000, 5000, 10000],
            value=5000,
        )

    with st.expander("📰 Online News & Buzz Impact", expanded=False):
        enable_buzz_impact = st.toggle(
            "Factor Online Buzz into Suggestions",
            value=True,
            help="Automatically nudges projections using live BBC, Sky, Guardian, r/FantasyPL & r/DraftEPL sentiment.",
        )
        buzz_max_pct = st.slider(
            "Max Buzz Impact (±%)",
            min_value=0,
            max_value=15,
            value=6,
            step=1,
            help="Caps how much online news/buzz can shift a player's projection (default ±6% keeps xG & odds in charge).",
        )
    eff_buzz_weight = (buzz_max_pct / 100.0) if enable_buzz_impact else 0.0

# Load live engine state + apply active overrides
try:
    base_state = load_base_engine_state(league_id, odds_api_key, market_weight)
except Exception as exc:
    st.error(
        f"Could not load FPL Draft League **{league_id}**. Double-check the League ID and try refreshing.\n\nDetails: `{exc}`"
    )
    st.stop()

active_overrides = st.session_state.get("user_overrides", {})
state = engine.apply_user_overrides(base_state, active_overrides, buzz_weight=eff_buzz_weight)

league_teams = state["league_teams"]
default_team_idx = league_teams.index("Matheo the goat") if "Matheo the goat" in league_teams else 0

with st.sidebar:
    my_team = st.selectbox("Your Team", options=league_teams, index=default_team_idx)

    my_roster_names = sorted(state["df"].loc[state["df"]["Owner Name"] == my_team, "web_name"].tolist())
    prot_w_key = f"protect_widget_{my_team}"
    # Apply any pending AI Scout auto-protections BEFORE instantiating this team's widget
    if "pending_protected_by_team" in st.session_state:
        pend_map = st.session_state.pop("pending_protected_by_team")
        for tm_k, p_list in pend_map.items():
            st.session_state["protected_by_team"][tm_k] = p_list
            if tm_k == my_team:
                st.session_state[prot_w_key] = [p for p in p_list if p in my_roster_names]
        _save_persisted_state()

    saved_team_prot = [
        p for p in st.session_state["protected_by_team"].get(my_team, []) if p in my_roster_names
    ]
    if prot_w_key not in st.session_state:
        st.session_state[prot_w_key] = saved_team_prot
    else:
        st.session_state[prot_w_key] = [p for p in st.session_state[prot_w_key] if p in my_roster_names]

    protect_players = st.multiselect(
        "🔒 Protect Players (Never Drop)",
        options=my_roster_names,
        key=prot_w_key,
        on_change=_sync_protect_for_team,
        args=(my_team,),
        help="Saved per team automatically — switching to a rival team will never erase your own protected players.",
    )
    st.session_state["protected_by_team"][my_team] = list(protect_players)

    with st.expander("🧠 My Strategy & Gut Feel (For AI Coach)", expanded=False):
        manager_notes = st.text_area(
            "Tell the AI Coach how you like to play",
            value="",
            placeholder="e.g. Hold proven premiums through cold streaks; favor high-upside attackers over safe defenders; don't drop Rashford yet.",
            height=95,
            label_visibility="collapsed",
        )

    with st.expander("🛡️ Waiver Drop-Guard Settings", expanded=False):
        enable_ros_guard = st.toggle("Protect Long-Term Value (ROS Guard)", value=True)
        include_returning_fas = st.toggle("Include Returning Injured/Susp FAs", value=True)
        protect_inj_xpts = st.number_input("Auto-Protect Injured Stars >=", min_value=0.0, max_value=6.0, value=3.2, step=0.2)
        ros_weight = st.slider("Long-Term vs. Short-Term Weight", min_value=0.0, max_value=5.0, value=2.5, step=0.5)
        max_ros_down = st.slider("Max Allowed Long-Term Drop", min_value=0.0, max_value=1.5, value=0.50, step=0.10)

    st.divider()
    scoring_label = "Head-to-Head (H2H)" if state["scoring_mode"] == "h" else "Classic (Total Points)"
    st.caption(f"**Upcoming:** GW {state['next_gw']}  •  **Format:** {scoring_label}")
    st.caption(f"**Odds Anchor:** {state['odds_status']}")
    st.caption(f"**Online Buzz:** {state.get('buzz_status', 'Off')}")
    if active_overrides:
        st.caption(f"**Custom Tweaks:** ✎ {len(active_overrides)} player(s) edited")


# =============================================================================
# SHARED COMPUTATIONS (UNIFIED ACROSS ALL TABS)
# =============================================================================
next_gw = state["next_gw"]
gws_4 = state["gws_4"]
gws_6 = state["gws_6"]

my_xi, my_bench, my_form, my_pts = engine.optimize_lineup(state, my_team)
mc = engine.run_correlated_monte_carlo(state, my_team, n_sims=n_sims)
waiver_mode = st.session_state["waiver_mode"]
hide_locked = st.session_state["hide_locked"]
ws = engine.run_waiver_suite(
    state=state,
    my_team=my_team,
    protect_players=protect_players,
    protect_injured_min_xpts=protect_inj_xpts,
    enable_ros_guard=enable_ros_guard,
    ros_weight=ros_weight,
    max_ros_downgrade=max_ros_down,
    include_returning_fas=include_returning_fas,
    waiver_mode=waiver_mode,
    hide_locked=hide_locked,
)
tf_default = engine.run_trade_finder(
    state=state,
    my_team=my_team,
    min_xi_gain=0.75,
    min_vorp_gain=0.00,
    min_rival_form=-0.25,
    healthy_only=True,
    target_rival="ALL",
)
pr_df = engine.compute_power_rankings(state)
action_plan = engine.build_weekly_action_plan(state, my_team, mc, ws, tf_default, pr_df)


# =============================================================================
# COMPACT HEADER + QUICK GLOSSARY
# =============================================================================
st.markdown(f"## ⚽ {my_team} — Gameweek {next_gw}")
odds_cls = "pill pill-green" if state["odds_status"].startswith("Active") else "pill"
ov_html = f'<span class="pill pill-amber">✎ {len(active_overrides)} Eye-Test Override(s)</span>' if active_overrides else ""
st.markdown(
    f'<div class="pill-row">'
    f'<span class="pill">GW {next_gw} Live</span>'
    f'<span class="pill">50/50 Ensemble + Injury Ramp</span>'
    f'<span class="pill">Waivers: {ws["waiver_mode_label"]}</span>'
    f'<span class="{odds_cls}">Odds: {state["odds_status"]}</span>'
    f'<span class="pill {"pill-green" if str(state.get("buzz_status", "")).startswith("Active") and enable_buzz_impact else ""}">Buzz: {state.get("buzz_status", "Off") if enable_buzz_impact else "Off"}</span>'
    f"{ov_html}"
    f"</div>",
    unsafe_allow_html=True,
)

with st.expander("❓ Quick Guide — What Do the Numbers Mean?", expanded=False):
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown("**GW Pts & Next 4 GWs**\n\nProjected points using our 50/50 model, fixture difficulty, and injury return timelines.")
    g2.markdown("**Rest of Season (ROS)**\n\nTrue per-game quality when healthy (ignores short-term fixtures so you don't drop stars).")
    g3.markdown("**Value vs. FA (VORP)**\n\nHow many points/GW better a player is than the best healthy Free Agent at that position.")
    g4.markdown("**Luck (+/-)**\n\nRecent actual points minus expected points. **Negative** = unlucky Buy-Low; **Positive** = hot Sell-High.")

tab_plan, tab_xi, tab_waivers, tab_trades, tab_tools, tab_ai = st.tabs([
    "⚡ Action Plan",
    "📋 Lineup & Sim",
    "🎯 Waivers",
    "🤝 Trades",
    "🔎 Tools & Intel",
    "🤖 AI Coach",
])


recap_gw, recap_matches = extract_latest_gw_box_scores(state)
matchday_recap_text, matchday_recap_rows = load_cached_matchday_recap(
    recap_gw,
    json.dumps(recap_matches, sort_keys=True),
    enable_web_read=enable_ai_web_search,
)

ai_context_text = build_ai_coach_context(
    state=state,
    my_team=my_team,
    my_xi=my_xi,
    my_bench=my_bench,
    my_form=my_form,
    my_pts=my_pts,
    mc=mc,
    ws=ws,
    tf=tf_default,
    action_plan=action_plan,
    matchday_recap_text=matchday_recap_text,
)

# =============================================================================
# TAB 1: ACTION PLAN (PLAIN-ENGLISH WEEKLY RECOMMENDATIONS)
# =============================================================================
with tab_plan:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"GW {next_gw} Optimal XI", f"{my_pts:.1f} pts", help=f"Best legal formation: {my_form}")
    k2.metric(
        "4-GW League Rank",
        f"#{action_plan['my_4gw_rank']} of {action_plan['n_teams']}",
        delta=f"{action_plan['gap_to_leader_4gw']:+.1f} pts vs #1" if action_plan["my_4gw_rank"] > 1 else "Projected #1",
    )
    if mc["is_h2h"] and mc["h2h_win_pct"] is not None:
        k3.metric(f"Win % vs {mc['h2h_opp']}", f"{mc['h2h_win_pct']:.1f}%")
    else:
        k3.metric("Top-Score Chance", f"{mc['my_top_score_pct']:.1f}%", help="Probability of outscoring the entire league this GW")
    k4.metric("Waiver Pick", f"#{ws['my_pick_num']} of {len(ws['waiver_order'])}", help=f"Order source: {ws['order_src']}")

    st.markdown("### Your Priority Moves This Week")
    if gemini_api_key.strip():
        ai_b1, ai_b2, ai_b3 = st.columns([1.3, 1.4, 1.3])
        with ai_b1:
            if st.button(f"🤖 Generate GW {next_gw} AI Gameplan", type="primary", use_container_width=True):
                with st.spinner("AI Coach is reviewing your squad, odds, waivers & news..."):
                    gp_prompt = (
                        f"Give me a tight, executive GW {next_gw} gameplan for {my_team} in 3 short sections: "
                        f"1) Start/Sit & Injury Call, 2) Exact Waiver Claim Order (using my active {ws['waiver_mode_label']} mode), "
                        f"and 3) Best Trade Offer to send right now. Keep it under 220 words."
                    )
                    st.session_state["ai_gameplan_by_team"][my_team] = call_gemini_coach(
                        gemini_api_key,
                        gemini_model,
                        ai_context_text,
                        [{"role": "user", "content": gp_prompt}],
                        use_web_search=enable_ai_web_search,
                        manager_notes=manager_notes,
                        state=state,
                        my_team=my_team,
                    )
                    _save_persisted_state()
        with ai_b2:
            if st.button("🔍 AI Scout → Sync Lineup & Waivers", use_container_width=True, help="Searches live football news & pressers to suggest xMins, Return-GW & Eye-Test updates for your model."):
                with st.spinner("AI Scout is searching live news for your squad & top Free Agents..."):
                    sugg, srcs, err = run_ai_scout_sync(
                        gemini_api_key,
                        gemini_model,
                        state,
                        my_team,
                        ws,
                        use_web_search=enable_ai_web_search,
                        manager_notes=manager_notes,
                        matchday_recap_text=matchday_recap_text,
                    )
                    st.session_state["ai_scout_suggestions"] = sugg
                    st.session_state["ai_scout_sources"] = srcs
                    st.session_state["ai_scout_msg"] = err

        if st.session_state.get("ai_scout_msg"):
            st.warning(st.session_state["ai_scout_msg"])

        if st.session_state.get("ai_scout_suggestions"):
            with st.container(border=True):
                st.markdown("**🔍 AI Scout Proposed Model Updates (Review & Apply to All Tabs)**")
                s_df = pd.DataFrame(st.session_state["ai_scout_suggestions"])
                if "protect" not in s_df.columns:
                    s_df["protect"] = False
                if "has_change" not in s_df.columns:
                    s_df["has_change"] = True
                s_df["action_lbl"] = s_df["has_change"].map(lambda x: "✏️ Update" if x else "✓ No Change")
                s_df["protect_lbl"] = s_df["protect"].map(lambda x: "🔒 Hold" if x else "")
                if "Owner" not in s_df.columns:
                    s_df["Owner"] = "My Squad"
                show_s = s_df[["action_lbl", "Owner", "web_name", "Pos", "Team", "xmins", "return_gw", "eye_pct", "protect_lbl", "reason"]].rename(columns={
                    "action_lbl": "Action",
                    "web_name": "Player",
                    "xmins": "Set Mins",
                    "return_gw": "Set Return GW",
                    "eye_pct": "Eye-Test %",
                    "protect_lbl": "Auto-Protect",
                    "reason": "Scout Reason",
                })
                st.dataframe(
                    show_s,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Set Mins": st.column_config.NumberColumn(format="%.0f"),
                        "Set Return GW": st.column_config.NumberColumn(format="%.0f"),
                        "Eye-Test %": st.column_config.NumberColumn(format="%+.1f%%"),
                    },
                )
                if st.session_state.get("ai_scout_sources"):
                    st.caption("🌐 **Live Web Sources Checked:** " + " • ".join(st.session_state["ai_scout_sources"]))
                sc_ok, sc_no, _ = st.columns([1.3, 0.9, 1.8])
                with sc_ok:
                    if st.button("✅ Apply to Lineup, Waivers & Trades", type="primary", use_container_width=True):
                        merged_ov = dict(st.session_state.get("user_overrides", {}))
                        merged_prot = list(st.session_state.get("protected_by_team", {}).get(my_team, []))
                        for item in st.session_state["ai_scout_suggestions"]:
                            if not item.get("has_change", True):
                                continue
                            pid = int(item["id"])
                            prev = merged_ov.get(pid, {})
                            merged_ov[pid] = {
                                "xmins": item["xmins"] if item["xmins"] is not None else prev.get("xmins"),
                                "return_gw": item["return_gw"] if item["return_gw"] is not None else prev.get("return_gw"),
                                "eye_pct": float(item["eye_pct"]) if abs(float(item["eye_pct"])) >= 0.5 else float(prev.get("eye_pct", 0.0) or 0.0),
                                "note": f"AI Scout: {item['reason']}"[:140],
                            }
                            if item.get("protect") and item.get("web_name") and item["web_name"] not in merged_prot:
                                merged_prot.append(item["web_name"])
                        st.session_state["user_overrides"] = merged_ov
                        st.session_state["pending_protected_by_team"] = {my_team: merged_prot}
                        _save_persisted_state()
                        st.session_state["ai_scout_suggestions"] = []
                        st.session_state["ai_scout_sources"] = []
                        st.session_state["ai_scout_msg"] = ""
                        st.rerun()
                with sc_no:
                    if st.button("✖️ Dismiss", use_container_width=True):
                        st.session_state["ai_scout_suggestions"] = []
                        st.session_state["ai_scout_sources"] = []
                        st.session_state["ai_scout_msg"] = ""
                        st.rerun()

        if st.session_state.get("ai_gameplan_by_team", {}).get(my_team):
            with st.container(border=True):
                st.markdown(f"**🤖 AI Coach — GW {next_gw} Executive Briefing**")
                st.markdown(st.session_state["ai_gameplan_by_team"][my_team])
    else:
        st.caption("💡 Add a free **Gemini API Key** in Streamlit Secrets (`GEMINI_API_KEY`) or **⚙️ Advanced Settings** to unlock the one-click **AI Gameplan** & **🤖 AI Coach** tab.")
    for idx, act in enumerate(action_plan["actions"], start=1):
        render_action_card(idx, act["category"], act["headline"], act["detail"], act["severity"])

    st.divider()
    ap_c1, ap_c2 = st.columns([1.35, 1.0])
    with ap_c1:
        st.markdown(f"#### Quick-Set Starting XI ({my_form})")
        q_xi = my_xi[["web_name", "Pos", "Team", "status", "Exp_Mins_GW1", "GW1_Proj", "Set_Pieces", "Override_Tag"]].copy()
        q_xi["status"] = fmt_status(q_xi["status"])
        st.dataframe(
            q_xi.rename(columns={
                "web_name": "Player", "status": "Status", "Exp_Mins_GW1": "Est. Mins",
                "GW1_Proj": f"GW {next_gw} Pts", "Set_Pieces": "Set Pieces", "Override_Tag": "✎",
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Est. Mins": st.column_config.NumberColumn(format="%.0f"),
                f"GW {next_gw} Pts": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    with ap_c2:
        st.markdown("#### Bench Order (Auto-Subs)")
        q_b = my_bench[["web_name", "Pos", "Team", "status", "Return_Est", "GW1_Proj"]].copy()
        q_b["status"] = fmt_status(q_b["status"])
        q_b.insert(0, "Order", ["GKP Sub"] + [f"Sub #{i}" for i in range(1, len(q_b))])
        st.dataframe(
            q_b.rename(columns={
                "web_name": "Player", "status": "Status",
                "Return_Est": "Return Est.", "GW1_Proj": f"GW {next_gw} Pts",
            }),
            use_container_width=True,
            hide_index=True,
            column_config={f"GW {next_gw} Pts": st.column_config.NumberColumn(format="%.2f")},
        )

    st.divider()
    st.markdown("#### 🩹 Your Injury & Return Watch")
    if not action_plan["injury_watch_df"].empty:
        iw_show = action_plan["injury_watch_df"].copy()
        iw_show["Status"] = fmt_status(iw_show["Status"])
        st.dataframe(
            iw_show.rename(columns={
                "Return_Est": "Est. Return",
                "GW1_Proj": f"GW {next_gw}",
                "4GW_Proj": "Next 4 GWs",
                "6GW_Proj": "Next 6 GWs",
                "When_Fit_ROS": "Healthy ROS",
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                f"GW {next_gw}": st.column_config.NumberColumn(format="%.2f"),
                "Next 4 GWs": st.column_config.NumberColumn(format="%.2f"),
                "Next 6 GWs": st.column_config.NumberColumn(format="%.2f"),
                "Healthy ROS": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption("Have fresher press-conference news? Update any player's exact Return GW in **🔎 Tools & Intel → Eye-Test & Injury Editor**.")
    else:
        st.success("Full bill of health — no injured, doubtful, or suspended players on your roster.")

    if not action_plan["swing_fa_df"].empty:
        with st.expander(f"📈 Fixture-Swing Free Agents to Watch (GW {gws_4[0]}–{gws_4[-1]})", expanded=False):
            st.caption("Healthy Free Agents entering a Top-5 Attacking (MID/FWD) or Top-5 Defensive (GKP/DEF) schedule.")
            st.dataframe(
                action_plan["swing_fa_df"].rename(columns={
                    "web_name": "Player", "Proj_4GW": "Next 4 GWs", "ROS_Val": "Rest of Season",
                    "Fix4_Mult": "Fixture Ease", "Set_Pieces": "Set Pieces", "Luck_Gap": "Luck (+/-)",
                }).round(2),
                use_container_width=True,
                hide_index=True,
            )


# =============================================================================
# TAB 2: LINEUP & MATCHUP SIMULATOR
# =============================================================================
with tab_xi:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Formation", my_form)
    c2.metric(f"GW {next_gw} Projected XI", f"{my_pts:.2f} pts")
    if mc["is_h2h"] and mc["h2h_win_pct"] is not None:
        c3.metric(f"Win % vs {mc['h2h_opp']}", f"{mc['h2h_win_pct']:.1f}%")
    else:
        c3.metric("Top-Score %", f"{mc['my_top_score_pct']:.1f}%")
    c4.metric("Floor / Ceiling", f"{mc['my_floor']:.1f} / {mc['my_ceil']:.1f}", help="10th percentile (bad week) vs. 90th percentile (big week)")

    st.info(f"**Strategy Note:** {mc['stance']}")

    st.markdown(f"### Optimal Starting XI — GW {next_gw}")
    xi_show = my_xi[[
        "web_name", "Pos", "Team", "status", "Exp_Mins_GW1",
        "GW1_Proj", "Fix1_Mult", "Proj_4GW", "ROS_Val", "VORP", "Set_Pieces", "Override_Tag",
    ]].copy()
    xi_show["status"] = fmt_status(xi_show["status"])
    st.dataframe(
        xi_show.rename(columns={
            "web_name": "Player", "status": "Status", "Exp_Mins_GW1": "Est. Mins",
            "GW1_Proj": f"GW {next_gw} Pts", "Fix1_Mult": "Fixture Ease",
            "Proj_4GW": "Next 4 GWs", "ROS_Val": "Rest of Season",
            "VORP": "Value vs. FA", "Set_Pieces": "Set Pieces", "Override_Tag": "✎",
        }),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Est. Mins": st.column_config.NumberColumn(format="%.0f", help="Expected minutes for GW1"),
            f"GW {next_gw} Pts": st.column_config.NumberColumn(format="%.2f", help="50/50 ensemble projected points"),
            "Fixture Ease": st.column_config.NumberColumn(format="%.2f", help=">1.10 = easy fixture; <0.90 = tough"),
            "Next 4 GWs": st.column_config.NumberColumn(format="%.2f"),
            "Rest of Season": st.column_config.NumberColumn(format="%.2f"),
            "Value vs. FA": st.column_config.NumberColumn(format="%+.2f"),
        },
    )

    st.markdown("#### Bench Priority (Auto-Sub Order)")
    b_show = my_bench[["web_name", "Pos", "Team", "status", "Return_Est", "GW1_Proj", "Proj_4GW", "ROS_Val"]].copy()
    b_show["status"] = fmt_status(b_show["status"])
    b_show.insert(0, "Slot", ["GKP Sub"] + [f"Sub #{i}" for i in range(1, len(b_show))])
    st.dataframe(
        b_show.rename(columns={
            "web_name": "Player", "status": "Status", "Return_Est": "Est. Return",
            "GW1_Proj": f"GW {next_gw} Pts", "Proj_4GW": "Next 4 GWs", "ROS_Val": "Rest of Season",
        }),
        use_container_width=True,
        hide_index=True,
        column_config={
            f"GW {next_gw} Pts": st.column_config.NumberColumn(format="%.2f"),
            "Next 4 GWs": st.column_config.NumberColumn(format="%.2f"),
            "Rest of Season": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    st.divider()
    st.markdown(f"### League Score Simulation ({n_sims:,} Simulated Gameweeks)")
    st.caption("Simulates each Premier League match scoreline first so teammates share realistic clean sheets.")

    col_mc_tbl, col_mc_chart = st.columns([1.25, 1.0])
    with col_mc_tbl:
        if mc["is_h2h"]:
            st.dataframe(mc["h2h_df"].drop(columns=["Raw_Opp"]).round(1), use_container_width=True, hide_index=True)
        else:
            cl_show = mc["classic_df"].drop(columns=["Raw_Team"]).rename(columns={
                "Mean_Pts": "Avg Pts", "vs_Leader": "vs. #1", "Exp_Rank": "Avg Rank",
                "Top_Score%": "Top Score %", "Top2%": "Top 2 %",
                "Floor(P10)": "Floor (P10)", "Ceil(P90)": "Ceiling (P90)",
            })
            st.dataframe(cl_show.round(1), use_container_width=True, hide_index=True)

    with col_mc_chart:
        bin_edges = np.arange(10, 92, 4)
        bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        chart_rows = []
        for tm in league_teams:
            counts, _ = np.histogram(mc["sim_scores"][tm], bins=bin_edges)
            pcts = counts / float(n_sims) * 100.0
            for mid, pct in zip(bin_mids, pcts):
                chart_rows.append({"Team": tm, "GW_Points": float(mid), "Probability_%": float(pct)})
        dist_chart = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_line(interpolate="monotone", strokeWidth=2.4)
            .encode(
                x=alt.X("GW_Points:Q", title=f"Simulated GW {next_gw} Points"),
                y=alt.Y("Probability_%:Q", title="Chance (%)"),
                color=alt.Color("Team:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Team", "GW_Points", alt.Tooltip("Probability_%:Q", format=".1f")],
            )
            .properties(height=290, title=f"GW {next_gw} Score Range by Manager")
        )
        st.altair_chart(dist_chart, use_container_width=True)

    if not mc["swap_df"].empty:
        with st.expander("🔀 Close Start/Sit Check (Bubble Starter vs. 1st Bench)", expanded=False):
            st.dataframe(mc["swap_df"].round(2), use_container_width=True, hide_index=True)

    if not state["market_df"].empty:
        with st.expander(f"🎲 GW {next_gw} Live Bookmaker Implied Goals & Clean Sheet Odds", expanded=False):
            st.dataframe(state["market_df"].round(2), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 3: WAIVERS & SNIPE RADAR
# =============================================================================
with tab_waivers:
    st.markdown("#### Waiver Strategy Mode")
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.button(
            "⚡ Hybrid (45/25/18/12 + ROS)",
            use_container_width=True,
            type="primary" if waiver_mode == "hybrid" else "secondary",
            on_click=_set_waiver_mode,
            args=("hybrid",),
            help="Best default: weights GW1 highest (45%), decays GW2-GW4 (25%/18%/12%), and protects long-term ROS value.",
        )
    with mc2:
        st.button(
            f"🎯 1-GW Stream (GW {next_gw} Only)",
            use_container_width=True,
            type="primary" if waiver_mode == "stream" else "secondary",
            on_click=_set_waiver_mode,
            args=("stream",),
            help="Best for churning your bottom 2-3 spots (5th DEF, 2nd GKP, flex attacker) for the best matchup this weekend.",
        )
    with mc3:
        st.button(
            "📊 Flat 4-GW + ROS",
            use_container_width=True,
            type="primary" if waiver_mode == "flat" else "secondary",
            on_click=_set_waiver_mode,
            args=("flat",),
            help="Treats GW1-GW4 equally (25% each) plus long-term ROS value.",
        )

    mode_expl = {
        "hybrid": f"Active: **Hybrid Mode** — Prioritizes GW {next_gw} (45%) while rewarding multi-week runs (25% / 18% / 12%) and protecting long-term ROS value.",
        "stream": f"Active: **1-GW Stream Mode** — Targets the highest single-week Starting-XI spike for GW {next_gw}. Lock your core 10-11 players under **🔒 Protect Players** in the sidebar first.",
        "flat": f"Active: **Flat 4-GW Mode** — Equal 25% weight on each of GW {gws_4[0]}–{gws_4[-1]} plus long-term ROS value.",
    }
    st.caption(mode_expl[waiver_mode])

    n_lk = ws.get("n_locked_fas", 0)
    lk_label = f"🔓 Hide Locked Players ({n_lk} currently locked)" if n_lk > 0 else "🔓 Hide Locked Players (none locked right now)"
    new_hide_locked = st.toggle(
        lk_label,
        value=hide_locked,
        help="Players recently dropped by another manager are locked until the next waiver run. Turn OFF if you want to include them while planning next week's waivers.",
    )
    if new_hide_locked != hide_locked:
        st.session_state["hide_locked"] = new_hide_locked
        st.rerun()

    order_str = " → ".join([f"**#{i + 1} {t}**" if t == my_team else f"#{i + 1} {t}" for i, t in enumerate(ws["waiver_order"])])
    st.markdown(f"**Waiver Order ({ws['order_src']}):** {order_str}")

    if ws.get("best_2move"):
        b2 = ws["best_2move"]
        if waiver_mode == "stream":
            b2_desc = f"Combined **+{b2['combined_gw1_gain']:.2f} GW {next_gw} XI pts** (4-GW: {b2['combined_4gw_gain']:+.2f}, Long-Term ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)."
        elif waiver_mode == "hybrid":
            b2_desc = f"Combined **+{b2['combined_horizon_gain']:.2f} Hybrid XI pts** (GW {next_gw}: {b2['combined_gw1_gain']:+.2f}, 4-GW: {b2['combined_4gw_gain']:+.2f}, Long-Term ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)."
        else:
            b2_desc = f"Combined **+{b2['combined_4gw_gain']:.2f} 4-GW XI pts** (GW {next_gw}: {b2['combined_gw1_gain']:+.2f}, Long-Term ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)."
        render_action_card(
            1,
            f"Recommended 2-Move Sequence • {ws['waiver_mode_label']}",
            f"Claim #1: Add {b2['claim_1']['Add_FA']} (Drop {b2['claim_1']['Drop']})  →  Claim #2: Add {b2['claim_2']['Add_FA']} (Drop {b2['claim_2']['Drop']})",
            b2_desc,
            "success",
        )

    w_title = f"Top 1-GW Stream Targets (GW {next_gw})" if waiver_mode == "stream" else f"Top Waiver Targets (GW {gws_4[0]}–{gws_4[-1]})"
    st.markdown(f"### {w_title}")

    pos_choice = st.radio(
        "Filter Waivers by Position",
        options=["🏆 All Positions", "🎯 FWD", "⚡ MID", "🛡️ DEF", "🧤 GKP"],
        horizontal=True,
        label_visibility="collapsed",
        key="waiver_pos_filter",
    )
    pos_map_choice = {
        "🎯 FWD": "FWD",
        "⚡ MID": "MID",
        "🛡️ DEF": "DEF",
        "🧤 GKP": "GKP",
    }

    if pos_choice == "🏆 All Positions":
        active_w_df = ws["priority_df"]
    else:
        sel_pos = pos_map_choice[pos_choice]
        active_w_df = ws.get("priority_by_pos", {}).get(sel_pos, pd.DataFrame())

    if not active_w_df.empty:
        pr_w = active_w_df.drop(columns=["Drop_ID", "Add_ID"]).rename(columns={
            "Add_FA": "Add Free Agent",
            "Set_Pieces": "Set Pieces",
            "Net_Score": "Overall Score",
            "GW1_XI_Gain": f"GW {next_gw} Gain",
            "Hybrid_XI_Gain": "Hybrid XI Gain",
            "4GW_XI_Gain": "4-GW XI Gain",
            "ROS_Delta": "Long-Term Δ",
            "Rival_Demand": "Rival Interest",
            "Claim_Priority": "Priority Tag",
        })
        st.dataframe(
            pr_w,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Overall Score": st.column_config.NumberColumn(format="%.2f", help="Ranking score for the active Waiver Mode"),
                f"GW {next_gw} Gain": st.column_config.NumberColumn(format="%+.2f", help=f"Immediate Starting-XI gain in GW {next_gw}"),
                "Hybrid XI Gain": st.column_config.NumberColumn(format="%+.2f", help="Time-decayed 4-GW XI gain (45% GW1 / 25% GW2 / 18% GW3 / 12% GW4)"),
                "4-GW XI Gain": st.column_config.NumberColumn(format="%+.2f", help="Flat 4-GW Starting-XI gain"),
                "Long-Term Δ": st.column_config.NumberColumn(format="%+.2f", help="Rest-of-season per-game quality change"),
            },
        )
        if pos_choice != "🏆 All Positions" and (active_w_df["Claim_Priority"] == "LATERAL / MARGINAL").any():
            st.caption("ℹ️ Rows tagged **LATERAL / MARGINAL** are the best available Free Agents at this position, even if they don't beat your current starter by a wide margin.")
    else:
        if pos_choice == "🏆 All Positions":
            st.success("Your squad is already stronger than available Free Agents under your current protection settings.")
        else:
            st.info(f"All your **{pos_map_choice[pos_choice]}** players are currently protected (or no eligible Free Agents exist). Unprotect a player in the left sidebar to see drop/add swaps.")

    st.divider()
    st.markdown("### Rival Snipe Radar (Who Your League Mates Likely Want)")
    st.dataframe(
        ws["radar_df"].rename(columns={
            "Top_Target_1": "Likely #1 Target",
            "Likely_Drop_1": "Likely Drop",
            "Backup_Target_2": "Backup Target",
        }),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("🧪 Simulate 1–3 Chained Waiver Claims Together", expanded=False):
        st.caption("Test multiple simultaneous drop/add claims to see your combined 4-GW, 6-GW, and Top-Score% jump.")
        df_all = state["df"]
        my_sq_w = df_all[df_all["Owner Name"] == my_team].sort_values(["Pos", "web_name"])
        fa_w_mask = (df_all["Owner Name"] == "Free Agent") & (df_all["Proj_6GW"] > 0)
        if hide_locked and "Is_Locked" in df_all.columns:
            fa_w_mask = fa_w_mask & (~df_all["Is_Locked"])
        fa_sq_w = df_all[fa_w_mask].sort_values("Proj_4GW", ascending=False).head(80)

        my_w_map = {f"{r['web_name']} ({r['Pos']} | {r['Team']} | ROS {r['ROS_Val']:.2f})": int(r["id"]) for _, r in my_sq_w.iterrows()}
        fa_w_map = {
            f"{r['web_name']}{' 🔒' if r.get('Is_Locked', False) else ''} ({r['Pos']} | {r['Team']} | 4GW {r['Proj_4GW']:.1f} | {r['Return_Est']})": int(r["id"])
            for _, r in fa_sq_w.iterrows()
        }

        n_claims = st.radio("How many moves to chain?", options=[1, 2, 3], horizontal=True, index=1)
        queued_moves = []
        for k in range(n_claims):
            qc1, qc2 = st.columns(2)
            with qc1:
                d_lbl = st.selectbox(f"Claim #{k + 1} — Drop", options=["— None —"] + list(my_w_map.keys()), key=f"wq_drop_{k}")
            with qc2:
                if d_lbl != "— None —":
                    d_pos = state["p_pos"][my_w_map[d_lbl]]
                    pos_fas = [lbl for lbl, pid in fa_w_map.items() if state["p_pos"][pid] == d_pos]
                else:
                    pos_fas = list(fa_w_map.keys())
                a_lbl = st.selectbox(f"Claim #{k + 1} — Add Free Agent", options=["— None —"] + pos_fas, key=f"wq_add_{k}")
            if d_lbl != "— None —" and a_lbl != "— None —":
                queued_moves.append((my_w_map[d_lbl], fa_w_map[a_lbl]))

        if queued_moves:
            q_res = engine.simulate_waiver_queue(state, my_team, queued_moves, n_sims=min(n_sims, 4000))
            if not q_res["valid"]:
                st.warning(q_res["error"])
            else:
                qm1, qm2, qm3, qm4, qm5 = st.columns(5)
                qm1.metric(f"GW {next_gw} Gain", f"{q_res['gw1_gain']:+.2f} pts")
                qm2.metric("4-GW XI Gain", f"{q_res['gain_4gw']:+.2f} pts")
                qm3.metric("6-GW XI Gain", f"{q_res['gain_6gw']:+.2f} pts")
                qm4.metric("Long-Term Δ", f"{q_res['ros_delta']:+.2f}/GW")
                qm5.metric("Top-Score % Δ", f"{q_res['mc_top_delta']:+.1f}%")
                st.dataframe(q_res["weekly_df"].round(2), use_container_width=True, hide_index=True)

    with st.expander("🔄 6-GW Goalkeeper & Defender Rotation Finders", expanded=False):
        rcol1, rcol2 = st.columns(2)
        with rcol1:
            st.markdown(f"**Best GKP Partners (GW {gws_6[0]}–{gws_6[-1]})**")
            if not ws["gkp_rot_df"].empty:
                st.dataframe(ws["gkp_rot_df"].round(2), use_container_width=True, hide_index=True)
            else:
                st.write("No goalkeeper data available.")
        with rcol2:
            st.markdown(f"**Best 5th-DEF Rotations (GW {gws_6[0]}–{gws_6[-1]})**")
            if not ws["def_rot_df"].empty:
                st.dataframe(ws["def_rot_df"].round(2), use_container_width=True, hide_index=True)
            else:
                st.write("All your defenders are currently protected.")

    if not ws["returning_fas_df"].empty:
        with st.expander("🩹 Returning Injured / Suspended Free-Agent Stashes", expanded=False):
            st.caption("High-upside Free Agents currently flagged who may be worth grabbing before rivals notice.")
            st_fa = ws["returning_fas_df"].copy()
            st_fa["status"] = fmt_status(st_fa["status"])
            st.dataframe(
                st_fa.rename(columns={
                    "web_name": "Player", "status": "Status", "Return_Est": "Est. Return",
                    "ROS_Val": "Healthy ROS", "Proj_4GW": "Next 4 GWs", "Proj_6GW": "Next 6 GWs",
                    "Set_Pieces": "Set Pieces", "news": "FPL News",
                }).round(2),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("📄 View All Qualifying Drop/Add Pairs (Top 18)", expanded=False):
        if not ws["waivers_df"].empty:
            st.dataframe(ws["waivers_df"].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("No qualifying moves.")


# =============================================================================
# TAB 4: TRADE FINDER & CUSTOM TRADE SANDBOX
# =============================================================================
with tab_trades:
    rivals_list = [t for t in league_teams if t != my_team]

    tc1, tc2, tc3 = st.columns([1.4, 1.2, 1.0])
    with tc1:
        target_rival = st.selectbox("Filter by Rival", options=["ALL"] + rivals_list)
    with tc2:
        min_xi_gain = st.slider("Minimum 4-GW XI Gain (pts)", min_value=0.0, max_value=5.0, value=0.75, step=0.25)
    with tc3:
        healthy_only = st.toggle("Healthy / Doubtful Only", value=True)

    with st.expander("More Trade Filters (VORP & Rival Form Pitch)", expanded=False):
        fc1, fc2 = st.columns(2)
        with fc1:
            min_vorp_gain = st.slider("Min Value vs. FA (VORP) Gain", min_value=-0.50, max_value=1.50, value=0.00, step=0.10)
        with fc2:
            min_rival_form = st.slider(
                "Min Rival Form Pitch",
                min_value=-2.0, max_value=2.0, value=-0.25, step=0.25,
                help="Positive means the players you send have higher recent FPL Form (easier to get accepted).",
            )

    tf = engine.run_trade_finder(
        state=state,
        my_team=my_team,
        min_xi_gain=min_xi_gain,
        min_vorp_gain=min_vorp_gain,
        min_rival_form=min_rival_form,
        healthy_only=healthy_only,
        target_rival=target_rival,
    )

    trade_rename = {
        "You_Give": "You Give",
        "You_Get": "You Get",
        "Your_4GW_XI_Gain": "Your 4-GW XI Δ",
        "Rival_4GW_XI_Gain": "Rival 4-GW XI Δ",
        "ROS_Delta": "Your Long-Term Δ",
        "Your_VORP_Gain": "VORP Δ",
        "Rival_Form_Gain": "Rival Form Pitch",
        "Luck_Edge": "Luck Edge",
    }

    st.markdown(f"### 🤝 True Win-Win Trades (Both Starting XIs Improve Over GW {gws_4[0]}–{gws_4[-1]})")
    if not tf["win_win"].empty:
        st.dataframe(tf["win_win"].head(10).rename(columns=trade_rename).round(2), use_container_width=True, hide_index=True)
    else:
        st.info("No pure Win-Win 2-for-2 trades matched — try lowering **Minimum 4-GW XI Gain** slightly.")

    tcol1, tcol2 = st.columns([1.3, 1.0])
    with tcol1:
        st.markdown("#### Top 2-for-2 Packages")
        if not tf["trades_2v2"].empty:
            st.dataframe(tf["trades_2v2"].head(12).rename(columns=trade_rename).round(2), use_container_width=True, hide_index=True)
        else:
            st.caption("No 2-for-2 packages matched.")
    with tcol2:
        st.markdown("#### Top 1-for-1 Steals")
        if not tf["trades_1v1"].empty:
            st.dataframe(tf["trades_1v1"].head(12).rename(columns=trade_rename).round(2), use_container_width=True, hide_index=True)
        else:
            st.caption("No 1-for-1 deals matched.")

    st.divider()
    st.markdown("### 🧪 Custom Trade Sandbox (Test Any Counteroffer)")
    sb1, sb2, sb3 = st.columns([1.0, 1.4, 1.4])
    my_sq = state["df"][state["df"]["Owner Name"] == my_team].sort_values(["Pos", "web_name"])

    with sb1:
        sb_rival = st.selectbox("Trade Partner", options=rivals_list, key="sb_rival")
    rv_sq = state["df"][state["df"]["Owner Name"] == sb_rival].sort_values(["Pos", "web_name"])

    my_opt_map = {f"{r['web_name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})": int(r["id"]) for _, r in my_sq.iterrows()}
    rv_opt_map = {f"{r['web_name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})": int(r["id"]) for _, r in rv_sq.iterrows()}

    with sb2:
        give_labels = st.multiselect("You Give", options=list(my_opt_map.keys()), key="sb_give")
    with sb3:
        get_labels = st.multiselect(f"You Get from {sb_rival}", options=list(rv_opt_map.keys()), key="sb_get")

    if give_labels or get_labels:
        eval_res = engine.evaluate_custom_trade(
            state=state,
            my_team=my_team,
            rival_team=sb_rival,
            give_ids=[my_opt_map[k] for k in give_labels],
            get_ids=[rv_opt_map[k] for k in get_labels],
        )
        if not eval_res["valid"]:
            st.warning(eval_res["error"])
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Your 4-GW XI Δ", f"{eval_res['my_xi_delta']:+.2f} pts")
            m2.metric(f"{sb_rival} 4-GW XI Δ", f"{eval_res['rv_xi_delta']:+.2f} pts")
            m3.metric("Your Long-Term Δ", f"{eval_res['ros_delta']:+.2f}/GW")
            m4.metric("Value vs. FA Δ", f"{eval_res['vorp_delta']:+.2f}")
            m5.metric("Rival Form Pitch", f"{eval_res['rival_form_delta']:+.2f}")

            if eval_res["verdict"].startswith("STRONG"):
                st.success(f"**Verdict:** {eval_res['verdict']}")
            elif eval_res["verdict"].startswith("DECLINE"):
                st.error(f"**Verdict:** {eval_res['verdict']}")
            else:
                st.info(f"**Verdict:** {eval_res['verdict']}")

            st.dataframe(eval_res["weekly_df"].round(2), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 5: TOOLS & INTEL (ONE CLEAN VIEW AT A TIME — ZERO CLUTTER)
# =============================================================================
with tab_tools:
    tool_view = st.radio(
        "Choose a Tool",
        options=[
            "📺 Matchday Recap",
            "📰 News & Buzz Radar",
            "👁️ Eye-Test & Injury Editor",
            "🔬 Player Breakdown",
            "📊 Power Rankings & Ticker",
            "🔍 Player Search",
            "🧪 Model Accuracy",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    # -------------------------------------------------------------------------
    # VIEW 0: LIVE ONLINE NEWS & COMMUNITY BUZZ RADAR
    # -------------------------------------------------------------------------
    if tool_view == "📺 Matchday Recap":
        st.markdown(f"### 📺 Gameweek {recap_gw} Full Matchday Recap ({len(matchday_recap_rows)} Finished Games)")
        st.caption(
            "Cached for 1 hour (click **🔄 Refresh Live Data** in the sidebar after new matches finish). "
            "Automatically fed into both your **🤖 AI Coach** and **🔍 AI Scout**."
        )
        if matchday_recap_rows:
            rec_df = pd.DataFrame(matchday_recap_rows)
            st.dataframe(
                rec_df[["Match", "Goals", "Assists", "Bonus", "Red Cards", "Report Headline", "Link"]],
                use_container_width=True,
                hide_index=True,
                column_config={"Link": st.column_config.LinkColumn("Article", display_text="Read")},
            )
            st.divider()
            st.markdown("#### Match Report Excerpts Read by AI")
            for row in matchday_recap_rows:
                with st.expander(f"{row['Match']} — {row['Goals']}", expanded=False):
                    st.markdown(f"**Assists:** {row['Assists']}  •  **Bonus:** {row['Bonus']}  •  **Red Cards:** {row['Red Cards']}")
                    if row["Recap Excerpt"]:
                        st.write(row["Recap Excerpt"])
                    if row["Link"]:
                        st.markdown(f"[Read full match report]({row['Link']})")
        else:
            st.info("No finished Premier League matches found yet for the latest Gameweek.")

    elif tool_view == "📰 News & Buzz Radar":
        st.markdown("### 📰 Live Online News & Community Buzz Radar")
        st.caption(
            f"Scans **BBC Sport**, **Sky Sports**, **The Guardian**, **r/FantasyPL**, and **r/DraftEPL** automatically. "
            f"Status: **{state.get('buzz_status', 'Off')}** | Current Projection Impact: **±{buzz_max_pct if enable_buzz_impact else 0}% max**."
        )

        df_bz = state["df"].copy()
        bz_players = df_bz[df_bz["Buzz_Mentions"] > 0].copy() if "Buzz_Mentions" in df_bz.columns else pd.DataFrame()

        if not bz_players.empty:
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("#### Your Squad in the News")
                my_bz = bz_players[bz_players["Owner Name"] == my_team].sort_values("Buzz_Score", ascending=True)
                if not my_bz.empty:
                    st.dataframe(
                        my_bz[["web_name", "Pos", "Team", "Buzz_Tag", "Buzz_Nudge_%", "Buzz_Mentions", "Buzz_Headline"]].rename(columns={
                            "web_name": "Player", "Buzz_Tag": "Signal", "Buzz_Nudge_%": "Model Nudge %",
                            "Buzz_Mentions": "Mentions", "Buzz_Headline": "Top Headline",
                        }),
                        use_container_width=True,
                        hide_index=True,
                        column_config={"Model Nudge %": st.column_config.NumberColumn(format="%+.1f%%")},
                    )
                else:
                    st.info("No breaking news or Reddit buzz matched your current 15 players.")

            with bc2:
                st.markdown("#### Trending Free Agents (Waiver Radar)")
                fa_bz = bz_players[bz_players["Owner Name"] == "Free Agent"].sort_values(
                    ["Buzz_Score", "Proj_4GW"], ascending=[False, False]
                ).head(15)
                if not fa_bz.empty:
                    st.dataframe(
                        fa_bz[["web_name", "Pos", "Team", "Buzz_Tag", "Buzz_Nudge_%", "Proj_4GW", "Buzz_Headline"]].rename(columns={
                            "web_name": "Player", "Buzz_Tag": "Signal", "Buzz_Nudge_%": "Model Nudge %",
                            "Proj_4GW": "Next 4 GWs", "Buzz_Headline": "Top Headline",
                        }),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Model Nudge %": st.column_config.NumberColumn(format="%+.1f%%"),
                            "Next 4 GWs": st.column_config.NumberColumn(format="%.2f"),
                        },
                    )
                else:
                    st.info("No Free Agents matched in the current news cycle.")

            st.divider()
            st.markdown("#### Latest Matched Headlines & Reddit Threads")
            feed_df = state.get("buzz_feed_df", pd.DataFrame())
            if not feed_df.empty:
                st.dataframe(
                    feed_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"Link": st.column_config.LinkColumn("Read", display_text="Open")},
                )
        else:
            st.info("No headlines matched players in this refresh. Click **🔄 Refresh Live Data** in the sidebar to re-scan.")

    # -------------------------------------------------------------------------
    # VIEW A: EYE-TEST, xMins & INJURY RETURN EDITOR
    # -------------------------------------------------------------------------
    elif tool_view == "👁️ Eye-Test & Injury Editor":
        st.markdown("### Eye-Test, Expected Minutes & Injury Return Editor")
        st.caption(
            "Adjust what stats miss — press-conference return dates, expected minutes, or a bounded eye-test boost/penalty (-15% to +15%). "
            "Click **Apply Overrides Live** to update every tab instantly."
        )

        sc1, sc2, sc3 = st.columns([1.3, 1.4, 1.0])
        with sc1:
            ed_scope = st.selectbox(
                "Show Players",
                options=["My Squad Only", "My Squad + Top Free Agents", "All Injured / Flagged Players", "All League Rostered Players"],
            )
        with sc2:
            ed_search = st.text_input("Search Player or Team", value="", key="ed_search")
        with sc3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Reset All Overrides", use_container_width=True):
                st.session_state["user_overrides"] = {}
                _save_persisted_state()
                st.rerun()

        df_ed_base = base_state["df"].copy()
        if ed_scope == "My Squad Only":
            sub_ed = df_ed_base[df_ed_base["Owner Name"] == my_team].copy()
        elif ed_scope == "My Squad + Top Free Agents":
            top_fa_ids = set(df_ed_base[df_ed_base["Owner Name"] == "Free Agent"].sort_values("Proj_4GW", ascending=False).head(25)["id"])
            sub_ed = df_ed_base[(df_ed_base["Owner Name"] == my_team) | (df_ed_base["id"].isin(top_fa_ids))].copy()
        elif ed_scope == "All Injured / Flagged Players":
            sub_ed = df_ed_base[(df_ed_base["status"].isin(["i", "d", "s"])) & ((df_ed_base["Owner Name"] != "Free Agent") | (df_ed_base["ROS_Val"] >= 3.0))].copy()
        else:
            sub_ed = df_ed_base[df_ed_base["Owner Name"] != "Free Agent"].copy()

        if ed_search.strip():
            q = ed_search.strip().lower()
            sub_ed = sub_ed[sub_ed["web_name"].str.lower().str.contains(q, na=False) | sub_ed["Team"].str.lower().str.contains(q, na=False)]

        sub_ed = sub_ed.sort_values(["Owner Name", "Pos", "Proj_4GW"], ascending=[True, True, False]).reset_index(drop=True)

        ed_rows = []
        for _, r in sub_ed.iterrows():
            pid = int(r["id"])
            ov = active_overrides.get(pid, {})
            ed_rows.append({
                "ID": pid,
                "Player": r["web_name"],
                "Pos": r["Pos"],
                "Team": r["Team"],
                "Status": STATUS_LABELS.get(str(r["status"]), str(r["status"])),
                "Auto Return": r["Return_Est"],
                "Auto Mins": round(float(r["Exp_Mins_GW1"]), 0),
                "Override_xMins": float(ov["xmins"]) if ov.get("xmins") is not None else np.nan,
                "Return_GW": int(ov["return_gw"]) if ov.get("return_gw") is not None else np.nan,
                "Eye_Test_%": float(ov.get("eye_pct", 0.0) or 0.0),
                "Note": str(ov.get("note", "") or ""),
                "FPL News": str(r["news"] or ""),
            })

        edited_df = st.data_editor(
            pd.DataFrame(ed_rows),
            use_container_width=True,
            hide_index=True,
            disabled=["ID", "Player", "Pos", "Team", "Status", "Auto Return", "Auto Mins", "FPL News"],
            column_config={
                "ID": st.column_config.NumberColumn("ID", width="small"),
                "Override_xMins": st.column_config.NumberColumn(
                    "Set Mins (0-90)", min_value=0, max_value=90, step=5,
                    help="Leave blank for automatic minutes. Enter 0 if ruled out, or 60-90 if nailed to start.",
                ),
                "Return_GW": st.column_config.NumberColumn(
                    "Set Return GW", min_value=next_gw, max_value=99, step=1,
                    help=f"Set exact return Gameweek (e.g. {next_gw + 1}). Enter 99 if out 6+ weeks.",
                ),
                "Eye_Test_%": st.column_config.NumberColumn(
                    "Eye-Test % (-15 to +15)", min_value=-15.0, max_value=15.0, step=2.5,
                    help="Small boost or penalty based on watching games.",
                ),
            },
            key=f"eye_editor_{ed_scope}",
        )

        bc1, bc2, bc3 = st.columns([1.2, 1.2, 1.6])
        with bc1:
            if st.button("✅ Apply Overrides Live", type="primary", use_container_width=True):
                new_ov = dict(active_overrides)
                for _, row in edited_df.iterrows():
                    pid = int(row["ID"])
                    xm_val = None if pd.isna(row["Override_xMins"]) else float(row["Override_xMins"])
                    rgw_val = None if pd.isna(row["Return_GW"]) else int(row["Return_GW"])
                    eye_val = 0.0 if pd.isna(row["Eye_Test_%"]) else float(np.clip(row["Eye_Test_%"], -15.0, 15.0))
                    note_val = "" if pd.isna(row["Note"]) else str(row["Note"]).strip()
                    if xm_val is not None or rgw_val is not None or abs(eye_val) > 1e-6 or note_val:
                        new_ov[pid] = {"xmins": xm_val, "return_gw": rgw_val, "eye_pct": eye_val, "note": note_val}
                    elif pid in new_ov:
                        del new_ov[pid]
                st.session_state["user_overrides"] = new_ov
                _save_persisted_state()
                st.rerun()

        with bc2:
            if active_overrides:
                ov_export = [
                    {
                        "id": pid,
                        "web_name": state["p_meta"][pid]["web_name"] if pid in state["p_meta"] else "",
                        "xmins": v.get("xmins"),
                        "return_gw": v.get("return_gw"),
                        "eye_pct": v.get("eye_pct", 0.0),
                        "note": v.get("note", ""),
                    }
                    for pid, v in active_overrides.items()
                ]
                st.download_button(
                    "⬇️ Save Overrides CSV",
                    data=pd.DataFrame(ov_export).to_csv(index=False).encode("utf-8"),
                    file_name=f"fpl_overrides_gw{next_gw}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with bc3:
            up_csv = st.file_uploader("Upload Saved Overrides CSV", type=["csv"], label_visibility="collapsed")
            if up_csv is not None:
                try:
                    imp_df = pd.read_csv(io.BytesIO(up_csv.getvalue()))
                    loaded_ov = {}
                    for _, r in imp_df.iterrows():
                        pid = int(r["id"])
                        loaded_ov[pid] = {
                            "xmins": None if pd.isna(r.get("xmins")) else float(r["xmins"]),
                            "return_gw": None if pd.isna(r.get("return_gw")) else int(r["return_gw"]),
                            "eye_pct": 0.0 if pd.isna(r.get("eye_pct")) else float(np.clip(r["eye_pct"], -15.0, 15.0)),
                            "note": "" if pd.isna(r.get("note")) else str(r["note"]),
                        }
                    st.session_state["user_overrides"] = loaded_ov
                    _save_persisted_state()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")

    # -------------------------------------------------------------------------
    # VIEW B: GLASS-BOX PLAYER BREAKDOWN
    # -------------------------------------------------------------------------
    elif tool_view == "🔬 Player Breakdown":
        st.markdown("### Glass-Box Player Inspector")
        st.caption("Pick any player to see exactly where their projected points come from and their 6-week return/fixture trajectory.")

        gb_pool = state["df"][(state["df"]["Owner Name"] != "Free Agent") | (state["df"]["Proj_6GW"] >= 8.0)].sort_values(
            ["Owner Name", "Proj_4GW"], ascending=[True, False]
        )
        gb_map = {
            f"{r['web_name']} ({r['Pos']} | {r['Team']} | {r['Owner Name']} | GW{next_gw}: {r['GW1_Proj']:.2f})": int(r["id"])
            for _, r in gb_pool.iterrows()
        }
        sel_gb = st.selectbox("Select Player", options=list(gb_map.keys()))
        if sel_gb:
            g_pid = gb_map[sel_gb]
            bd = state["p_gw1_breakdown"][g_pid]
            meta = state["p_meta"][g_pid]

            gm1, gm2, gm3, gm4, gm5 = st.columns(5)
            gm1.metric(f"GW {next_gw} Projection", f"{bd['Ensemble_GW1']:.2f} pts")
            gm2.metric("V1 / V2.5 Split", f"{bd['V1_GW1']:.2f} / {bd['V25_GW1']:.2f}")
            gm3.metric("Est. Minutes", f"{bd['Exp_Mins_GW1']:.0f} min")
            gm4.metric("Return Status", bd["Return_Est"])
            gm5.metric("Price / Prior PPG", f"£{bd['Price']:.1f}m / {bd['Past_PPG']:.2f}")

            notes = []
            if bd["Set_Pieces"]:
                notes.append(f"**Set Pieces:** {bd['Set_Pieces']}")
            if bd["News"]:
                notes.append(f"**FPL News:** {bd['News']}")
            if bd["Note"]:
                notes.append(f"**Your Note:** {bd['Note']}")
            if notes:
                st.info("  |  ".join(notes))

            gc1, gc2 = st.columns(2)
            with gc1:
                comp_df = pd.DataFrame([
                    {"Category": k.replace("_", " "), "Expected_Pts": float(bd[k])}
                    for k in ["App", "Goals", "Assists", "Clean_Sheet", "GC_Pen", "Saves", "DefCon", "Bonus", "Cards"]
                    if abs(float(bd[k])) > 0.005
                ])
                comp_chart = (
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("Expected_Pts:Q", title=f"GW {next_gw} Point Contribution"),
                        y=alt.Y("Category:N", sort="-x", title=None),
                        color=alt.condition(alt.datum.Expected_Pts >= 0, alt.value("#10b981"), alt.value("#ef4444")),
                        tooltip=["Category", alt.Tooltip("Expected_Pts:Q", format="+.2f")],
                    )
                    .properties(height=270, title=f"Where {meta['display_name']}'s GW {next_gw} Points Come From")
                )
                st.altair_chart(comp_chart, use_container_width=True)

            with gc2:
                traj_df = pd.DataFrame({
                    "Gameweek": [f"GW {g}" for g in gws_6],
                    "Projected_Pts": bd["Weekly_6GW"],
                    "Availability_%": [p * 100.0 for p in bd["Weekly_Avail"]],
                })
                traj_chart = (
                    alt.Chart(traj_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#3b82f6")
                    .encode(
                        x=alt.X("Gameweek:N", sort=None),
                        y=alt.Y("Projected_Pts:Q", title="Projected Points"),
                        tooltip=["Gameweek", alt.Tooltip("Projected_Pts:Q", format=".2f"), alt.Tooltip("Availability_%:Q", format=".0f")],
                    )
                    .properties(height=270, title=f"6-Week Trajectory (GW {gws_6[0]}–{gws_6[-1]})")
                )
                st.altair_chart(traj_chart, use_container_width=True)

    # -------------------------------------------------------------------------
    # VIEW C: POWER RANKINGS & 6-GW SPLIT FIXTURE TICKER
    # -------------------------------------------------------------------------
    elif tool_view == "📊 Power Rankings & Ticker":
        pcol1, pcol2 = st.columns([1.45, 1.0])
        with pcol1:
            st.markdown("### League Power Rankings")
            st.caption("Green = strong position group vs. Free Agents; Red = weakest spot on that roster.")
            vorp_cols = ["GKP_VORP", "DEF_VORP", "MID_VORP", "FWD_VORP", "Total_VORP"]
            styled_pr = _style_rdylgn(
                pr_df.style.format(precision=2), subset=vorp_cols, vmin=-1.5, vmax=1.5
            )
            st.dataframe(styled_pr, use_container_width=True, hide_index=True)

        with pcol2:
            st.markdown(f"### 4-GW Starting XI Race (GW {gws_4[0]}–{gws_4[-1]})")
            pr_chart = (
                alt.Chart(pr_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("Proj_4GW_XI:Q", title="Projected 4-GW Starting XI Points"),
                    y=alt.Y("Team:N", sort="-x", title=None),
                    color=alt.condition(alt.datum.Team == my_team, alt.value("#10b981"), alt.value("#3b82f6")),
                    tooltip=["Team", alt.Tooltip("Proj_4GW_XI:Q", format=".2f"), alt.Tooltip("Avg_Per_GW:Q", format=".2f")],
                )
                .properties(height=250)
            )
            st.altair_chart(pr_chart, use_container_width=True)

        st.divider()
        st.markdown(f"### 6-GW Fixture Ticker (GW {gws_6[0]}–{gws_6[-1]})")
        tick_mode = st.radio(
            "Schedule Lens (Higher Ease = Better Fixtures)",
            options=["Attack", "Defense", "Combined"],
            horizontal=True,
        )
        ticker_df = engine.compute_fixture_ticker(state, mode=tick_mode)
        styled_ticker = _style_rdylgn(
            ticker_df.style.format({"Next4_Ease": "{:.2f}", "Next6_Ease": "{:.2f}"}),
            subset=["Next4_Ease", "Next6_Ease"],
            vmin=0.80,
            vmax=1.22,
        )
        st.dataframe(styled_ticker, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # VIEW D: PLAYER SEARCH & BUY-LOW / SELL-HIGH SCANNER
    # -------------------------------------------------------------------------
    elif tool_view == "🔍 Player Search":
        st.markdown("### Player Explorer & Buy-Low / Sell-High Scanner")
        ec1, ec2, ec3, ec4, ec5 = st.columns([1.2, 1.0, 0.9, 1.1, 1.2])
        with ec1:
            owner_filter = st.multiselect("Owner", options=["Free Agent"] + league_teams, default=["Free Agent", my_team])
        with ec2:
            pos_filter = st.multiselect("Position", options=["GKP", "DEF", "MID", "FWD"], default=["GKP", "DEF", "MID", "FWD"])
        with ec3:
            status_filter = st.multiselect("Status", options=["a", "d", "i", "s", "u"], default=["a", "d", "i", "s"])
        with ec4:
            sort_col = st.selectbox("Sort By", options=["Proj_4GW", "GW1_Proj", "Proj_6GW", "VORP", "ROS_Val", "Luck_Gap"])
        with ec5:
            search_q = st.text_input("Search Name / Team", value="")

        exp_df = state["df"].copy()
        if owner_filter:
            exp_df = exp_df[exp_df["Owner Name"].isin(owner_filter)]
        if pos_filter:
            exp_df = exp_df[exp_df["Pos"].isin(pos_filter)]
        if status_filter:
            exp_df = exp_df[exp_df["status"].isin(status_filter)]
        if search_q.strip():
            q = search_q.strip().lower()
            exp_df = exp_df[
                exp_df["web_name"].str.lower().str.contains(q, na=False)
                | exp_df["Team"].str.lower().str.contains(q, na=False)
            ]

        asc = sort_col == "Luck_Gap"
        exp_show = exp_df.sort_values(sort_col, ascending=asc).head(60)[[
            "web_name", "Pos", "Team", "Owner Name", "status", "Return_Est", "Set_Pieces",
            "GW1_Proj", "Proj_4GW", "Proj_6GW", "ROS_Val", "VORP", "Luck_Gap", "Fix4_Mult", "Override_Tag",
        ]].copy()
        if "Is_Locked" in exp_df.columns:
            lk_series = exp_df.loc[exp_show.index, "Is_Locked"]
            exp_show["Owner Name"] = np.where(lk_series, "🔒 Locked (Waiver)", exp_show["Owner Name"])
        exp_show["status"] = fmt_status(exp_show["status"])
        st.dataframe(
            exp_show.rename(columns={
                "web_name": "Player", "Owner Name": "Owner", "status": "Status",
                "Return_Est": "Est. Return", "Set_Pieces": "Set Pieces",
                "GW1_Proj": f"GW {next_gw}", "Proj_4GW": "Next 4 GWs", "Proj_6GW": "Next 6 GWs",
                "ROS_Val": "Rest of Season", "VORP": "Value vs. FA",
                "Luck_Gap": "Luck (+/-)", "Fix4_Mult": "Fixture Ease", "Override_Tag": "✎",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # VIEW E: MODEL ACCURACY & TEAM RATINGS (BACKTEST DIAGNOSTICS)
    # -------------------------------------------------------------------------
    else:
        bt = state["backtest"]
        st.markdown("### Model Accuracy & Live Team Strength")
        st.caption(f"Zero-Lookahead Walk-Forward Verification — {bt['split_info']}")

        if not bt["leaderboard"].empty:
            bcol1, bcol2 = st.columns([1.3, 1.0])
            with bcol1:
                st.markdown("#### Out-of-Sample Model Leaderboard")
                st.dataframe(bt["leaderboard"].round(3), use_container_width=True, hide_index=True)
            with bcol2:
                st.markdown("#### Ensemble Accuracy by Position")
                st.dataframe(bt["pos_accuracy"].round(3), use_container_width=True, hide_index=True)

            with st.expander("⚙️ View Learned V1 & V2.5 Model Weights", expanded=False):
                p1, p2 = st.columns(2)
                with p1:
                    st.dataframe(bt["v1_params_df"].round(3), use_container_width=True, hide_index=True)
                with p2:
                    st.dataframe(bt["ridge_coefs_df"].round(3), use_container_width=True, hide_index=True)
        else:
            st.info(bt["split_info"])

        st.divider()
        st.markdown("#### Live Home/Away Team xG & xGC Ratings")
        st.caption("Attack > 1.00 = stronger attack | Def_Leak < 1.00 = stingier defense")
        st.dataframe(state["team_ratings_df"].round(3), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 6: AI COACH (INTERACTIVE GEMINI CHAT GROUNDED IN LIVE ENGINE DATA)
# =============================================================================
with tab_ai:
    st.markdown(f"### 🤖 AI Draft Coach — {my_team} (GW {next_gw})")
    st.caption(
        f"Powered by **{gemini_model}** {'• 🌐 **Live Google Search ON**' if enable_ai_web_search else ''} • "
        f"Combines your live projections, all 4 league rosters, full Free Agent pool, and real-world football scouting."
    )

    if not gemini_api_key.strip():
        st.info(
            "**One-Time Free Setup (30 seconds):**\n"
            "1. Get a free API key at [aistudio.google.com](https://aistudio.google.com/) (no credit card required).\n"
            "2. Open **Manage app** (bottom-right) → **`⋮`** → **Settings** → **Secrets** and add:\n"
            "```toml\nGEMINI_API_KEY = \"paste_your_key_here\"\n```\n"
            "3. Reboot the app — or paste the key directly into **⚙️ Advanced Settings** in the left sidebar to test immediately."
        )
    else:
        q_col1, q_col2, q_col3, q_col4 = st.columns(4)
        quick_q = None
        with q_col1:
            if st.button(f"📋 Full GW {next_gw} Gameplan", use_container_width=True):
                quick_q = f"Give me my complete GW {next_gw} gameplan: lineup, exact waiver claim order, and best trade to send."
        with q_col2:
            if st.button(f"🎯 Best 1-Week Streamers", use_container_width=True):
                quick_q = f"Who are the best single-week streamers for GW {next_gw} and who should I drop for them?"
        with q_col3:
            if st.button("🩹 Injury & Buzz Check", use_container_width=True):
                quick_q = "Review my injured/doubtful players and any online news/buzz risks. Who should I hold vs. cut?"
        with q_col4:
            if st.button("💬 Write Trade Pitch", use_container_width=True):
                quick_q = "Pick my single best trade target and write a short, persuasive text message I can send my friend to get it accepted."

        c_clear, _ = st.columns([1, 4])
        with c_clear:
            if st.session_state["ai_chat_history"] and st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state["ai_chat_history"] = []
                st.rerun()

        for msg in st.session_state["ai_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input(f"Ask about GW {next_gw} lineups, waivers, trades, or players...")
        prompt_to_send = quick_q or user_msg

        if prompt_to_send:
            st.session_state["ai_chat_history"].append({"role": "user", "content": prompt_to_send})
            with st.chat_message("user"):
                st.markdown(prompt_to_send)
            with st.chat_message("assistant"):
                with st.spinner("Analyzing your live league data..."):
                    reply = call_gemini_coach(
                        gemini_api_key,
                        gemini_model,
                        ai_context_text,
                        st.session_state["ai_chat_history"],
                        use_web_search=enable_ai_web_search,
                        manager_notes=manager_notes,
                        state=state,
                        my_team=my_team,
                    )
                st.markdown(reply)
            st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})

        with st.expander("🔍 View Live Data Snapshot Sent to AI Coach", expanded=False):
            st.code(ai_context_text, language="text")
