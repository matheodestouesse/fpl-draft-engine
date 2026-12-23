"""
FPL Draft Analytics — Production Streamlit Web App (v2.6)
---------------------------------------------------------
Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    Push `app.py`, `engine.py`, and `requirements.txt` to GitHub and connect at share.streamlit.io
"""

from __future__ import annotations

import io
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import engine

# =============================================================================
# PAGE CONFIG & CLEAN STYLING
# =============================================================================
st.set_page_config(
    page_title="FPL Draft Analytics Engine",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.3rem; padding-bottom: 2rem; }
        div[data-testid="stMetricValue"] { font-size: 1.5rem; }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
            background: rgba(59, 130, 246, 0.14);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.3);
        }
        .status-pill-green {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .status-pill-amber {
            background: rgba(245, 158, 11, 0.14);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# CACHED DATA LOADER
# =============================================================================
@st.cache_data(ttl=1800, show_spinner="Pulling live FPL Draft API data & training 50/50 ensemble...")
def load_base_engine_state(league_id: int, odds_api_key: str, market_weight: float):
    return engine.build_engine_state(
        league_id=league_id,
        odds_api_key=odds_api_key.strip() or None,
        market_weight=market_weight,
    )


if "user_overrides" not in st.session_state:
    st.session_state["user_overrides"] = {}


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
with st.sidebar:
    st.title("⚽ FPL Draft Engine")
    st.caption(f"v{engine.ENGINE_VERSION} • 50/50 Ensemble + Injury & Eye-Test Intelligence")

    league_id = int(
        st.number_input(
            "FPL Draft League ID",
            min_value=1,
            value=128714,
            step=1,
            help="Find this in your FPL Draft league URL: draft.premierleague.com/league/<ID>",
        )
    )

    with st.expander("Live Bookmaker Odds Anchor (Optional)", expanded=False):
        default_odds_key = ""
        try:
            default_odds_key = st.secrets.get("ODDS_API_KEY", "")
        except Exception:
            default_odds_key = ""

        odds_api_key = st.text_input(
            "The Odds API Key",
            value=default_odds_key,
            type="password",
            help="Free tier gives 500 credits/month. Leave blank to use zero-lookahead xG/xGC ratings.",
        )
        market_weight = st.slider(
            "GW1 Market Anchor Weight",
            min_value=0.0,
            max_value=1.0,
            value=0.75,
            step=0.05,
            help="Weight placed on live bookmaker implied team goals vs. xG model for the upcoming Gameweek.",
        )

    n_sims = st.select_slider(
        "Monte Carlo Simulations",
        options=[2000, 5000, 10000],
        value=5000,
    )

    if st.button("🔄 Refresh Live Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Load live engine state + apply any active Eye-Test / xMins / Return-GW overrides
try:
    base_state = load_base_engine_state(league_id, odds_api_key, market_weight)
except Exception as exc:
    st.error(
        f"Could not load FPL Draft League **{league_id}**. Verify the League ID and internet connection.\n\nDetails: `{exc}`"
    )
    st.stop()

active_overrides = st.session_state.get("user_overrides", {})
state = engine.apply_user_overrides(base_state, active_overrides) if active_overrides else base_state

league_teams = state["league_teams"]
default_team_idx = league_teams.index("Matheo the goat") if "Matheo the goat" in league_teams else 0

with st.sidebar:
    my_team = st.selectbox("Your Team", options=league_teams, index=default_team_idx)

    my_roster_names = sorted(state["df"].loc[state["df"]["Owner Name"] == my_team, "web_name"].tolist())
    protect_players = st.multiselect(
        "Protect Players (Untouchables)",
        options=my_roster_names,
        default=[],
        help="Locked players are never suggested as waiver drops in your Action Plan or Waivers tab.",
    )

    with st.expander("Waiver & Drop Guard Defaults", expanded=False):
        enable_ros_guard = st.toggle("Enable ROS Drop Guard", value=True)
        include_returning_fas = st.toggle("Include Returning Injured/Susp FAs", value=True)
        protect_inj_xpts = st.number_input("Protect Injured >= ROS", min_value=0.0, max_value=6.0, value=3.2, step=0.2)
        ros_weight = st.slider("ROS Blend Weight", min_value=0.0, max_value=5.0, value=2.5, step=0.5)
        max_ros_down = st.slider("Max ROS Downgrade", min_value=0.0, max_value=1.5, value=0.50, step=0.10)

    st.divider()
    scoring_label = "Head-to-Head (H2H)" if state["scoring_mode"] == "h" else "Classic (Total Points)"
    st.markdown(f"**Next Gameweek:** GW {state['next_gw']}")
    st.markdown(f"**League Format:** {scoring_label}")
    st.markdown(f"**Odds Anchor:** {state['odds_status']}")
    st.markdown(f"**Active Overrides:** {len(active_overrides)} player(s)")


# =============================================================================
# SHARED COMPUTATIONS (FAST & UNIFIED ACROSS TABS)
# =============================================================================
next_gw = state["next_gw"]
gws_4 = state["gws_4"]
gws_6 = state["gws_6"]

my_xi, my_bench, my_form, my_pts = engine.optimize_lineup(state, my_team)
mc = engine.run_correlated_monte_carlo(state, my_team, n_sims=n_sims)
ws = engine.run_waiver_suite(
    state=state,
    my_team=my_team,
    protect_players=protect_players,
    protect_injured_min_xpts=protect_inj_xpts,
    enable_ros_guard=enable_ros_guard,
    ros_weight=ros_weight,
    max_ros_downgrade=max_ros_down,
    include_returning_fas=include_returning_fas,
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
# HEADER & STATUS PILLS
# =============================================================================
st.markdown(f"### FPL Draft Command Center — **{my_team}** (GW {next_gw})")
odds_pill_cls = "status-pill status-pill-green" if state["odds_status"].startswith("Active") else "status-pill"
ov_pill = (
    f'<span class="status-pill status-pill-amber">✎ {len(active_overrides)} Eye-Test Override(s) Active</span>'
    if active_overrides
    else ""
)
st.markdown(
    f'<span class="status-pill">GW {next_gw} Live</span>'
    f'<span class="status-pill">v{engine.ENGINE_VERSION} Ensemble + Injury Ramp</span>'
    f'<span class="{odds_pill_cls}">Odds: {state["odds_status"]}</span>'
    f"{ov_pill}",
    unsafe_allow_html=True,
)

tab_plan, tab_xi, tab_waivers, tab_trades, tab_eye, tab_power, tab_bt = st.tabs([
    "⚡ Action Plan",
    "📋 Starting XI & Sim",
    "🎯 Waivers & Snipe Radar",
    "🤝 Trade Finder & Sandbox",
    "👁️ Eye-Test & Glass-Box",
    "📊 Power Rankings & Ticker",
    "🧪 Backtest",
])


# =============================================================================
# TAB 1: WEEKLY ACTION PLAN (DEDICATED RECOMMENDATIONS HUB)
# =============================================================================
with tab_plan:
    st.subheader(f"GW {next_gw} Weekly Recommendations — What To Do Right Now")
    st.caption(
        "Synthesizes your Optimal XI, ROS-guarded Waivers, Returning Injured Stars, Rival Demand, and Win-Win Trades into one checklist."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"GW {next_gw} Optimal XI ({my_form})", f"{my_pts:.2f} pts")
    k2.metric(
        f"4-GW XI Rank (GW {gws_4[0]}–{gws_4[-1]})",
        f"#{action_plan['my_4gw_rank']} of {action_plan['n_teams']}",
        delta=f"{action_plan['gap_to_leader_4gw']:+.1f} vs #1" if action_plan["my_4gw_rank"] > 1 else "Projected #1",
    )
    if mc["is_h2h"] and mc["h2h_win_pct"] is not None:
        k3.metric(f"H2H Win % vs. {mc['h2h_opp']}", f"{mc['h2h_win_pct']:.1f}%")
    else:
        k3.metric("Weekly Top-Score %", f"{mc['my_top_score_pct']:.1f}%")
    k4.metric("Waiver Priority Pick", f"#{ws['my_pick_num']} of {len(ws['waiver_order'])}")

    st.divider()
    st.markdown("#### Priority Move Checklist")

    for idx, act in enumerate(action_plan["actions"], start=1):
        msg = f"**{idx}. {act['category']}:** {act['headline']}\n\n{act['detail']}"
        if act["severity"] == "success":
            st.success(msg)
        elif act["severity"] == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    st.divider()
    ap_c1, ap_c2 = st.columns([1.35, 1.0])
    with ap_c1:
        st.markdown(f"#### Quick-Set Lineup (GW {next_gw} — {my_form})")
        quick_xi = my_xi[["web_name", "Pos", "Team", "status", "Exp_Mins_GW1", "GW1_Proj", "Set_Pieces", "Override_Tag"]].copy()
        st.dataframe(
            quick_xi.rename(columns={
                "web_name": "Player", "Exp_Mins_GW1": "xMins",
                "GW1_Proj": f"GW{next_gw}_Proj", "Set_Pieces": "SP", "Override_Tag": "✎",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    with ap_c2:
        st.markdown("#### Bench Priority (Auto-Sub Order)")
        quick_b = my_bench[["web_name", "Pos", "Team", "status", "Return_Est", "GW1_Proj", "Proj_4GW"]].copy()
        quick_b.insert(0, "Slot", ["GKP Sub"] + [f"Sub #{i}" for i in range(1, len(quick_b))])
        st.dataframe(
            quick_b.rename(columns={
                "web_name": "Player", "Return_Est": "Return",
                "GW1_Proj": f"GW{next_gw}", "Proj_4GW": "4GW",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("#### Injury & Return Watch (Your Flagged Players)")
    if not action_plan["injury_watch_df"].empty:
        st.dataframe(action_plan["injury_watch_df"].round(2), use_container_width=True, hide_index=True)
    else:
        st.success("Full bill of health — no injured, doubtful, or suspended players on your roster.")

    if not action_plan["swing_fa_df"].empty:
        st.divider()
        st.markdown(f"#### Fixture-Swing Free Agents to Target Ahead of the Crowd (GW {gws_4[0]}–{gws_4[-1]})")
        st.caption("Healthy Free Agents playing for Top-5 Attacking (MID/FWD) or Top-5 Defensive (GKP/DEF) clubs over the next 4 weeks.")
        st.dataframe(action_plan["swing_fa_df"].round(2), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 2: STARTING XI & CORRELATED MATCHUP SIMULATOR
# =============================================================================
with tab_xi:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Optimal Formation", my_form)
    c2.metric(f"GW {next_gw} Projected XI", f"{my_pts:.2f} pts")
    if mc["is_h2h"] and mc["h2h_win_pct"] is not None:
        c3.metric(f"Win % vs. {mc['h2h_opp']}", f"{mc['h2h_win_pct']:.1f}%")
    else:
        c3.metric("League Top-Score %", f"{mc['my_top_score_pct']:.1f}%")
    c4.metric("Floor (P10) / Ceil (P90)", f"{mc['my_floor']:.1f} / {mc['my_ceil']:.1f}")

    st.info(f"**Tactical Stance:** {mc['stance']}")

    col_xi, col_bench = st.columns([1.65, 1.0])
    xi_display_cols = [
        "web_name", "Pos", "Team", "status", "Exp_Mins_GW1",
        "GW1_Proj", "Fix1_Mult", "Proj_4GW", "ROS_Val", "VORP", "Set_Pieces", "Override_Tag",
    ]

    with col_xi:
        st.subheader(f"Optimal Starting XI (GW {next_gw})")
        st.dataframe(
            my_xi[xi_display_cols].rename(columns={
                "web_name": "Player", "Exp_Mins_GW1": "xMins", "GW1_Proj": f"GW{next_gw}_Proj",
                "Fix1_Mult": "Fix1", "Proj_4GW": "4GW_Pts", "ROS_Val": "ROS",
                "Set_Pieces": "SP", "Override_Tag": "✎",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    with col_bench:
        st.subheader("Bench Order (Auto-Sub Priority)")
        bench_show = my_bench[["web_name", "Pos", "Team", "status", "Return_Est", "GW1_Proj", "Proj_4GW", "ROS_Val"]].copy()
        bench_show.insert(0, "Slot", ["GKP Sub"] + [f"Outfield #{i}" for i in range(1, len(bench_show))])
        st.dataframe(
            bench_show.rename(columns={
                "web_name": "Player", "Return_Est": "Return",
                "GW1_Proj": f"GW{next_gw}_Proj", "Proj_4GW": "4GW_Pts", "ROS_Val": "ROS",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader(f"Correlated Match-Level Monte Carlo ({n_sims:,} Sims)")

    col_mc_tbl, col_mc_chart = st.columns([1.25, 1.0])
    with col_mc_tbl:
        if mc["is_h2h"]:
            st.caption(f"Official H2H Matchup: **{my_team}** vs. **{mc['h2h_opp']}** (teammates share exact simulated clean sheets)")
            st.dataframe(mc["h2h_df"].drop(columns=["Raw_Opp"]).round(1), use_container_width=True, hide_index=True)
        else:
            st.caption("Classic Total-Points League Projection (teammates share exact simulated clean sheets)")
            st.dataframe(mc["classic_df"].drop(columns=["Raw_Team"]).round(1), use_container_width=True, hide_index=True)

        if not mc["swap_df"].empty:
            st.markdown("**Bubble Starter vs. 1st Bench Sensitivity**")
            st.dataframe(mc["swap_df"].round(2), use_container_width=True, hide_index=True)

    with col_mc_chart:
        bin_edges = np.arange(10, 92, 4)
        bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        chart_rows = []
        for tm in league_teams:
            counts, _ = np.histogram(mc["sim_scores"][tm], bins=bin_edges)
            pcts = counts / float(n_sims) * 100.0
            for mid, pct in zip(bin_mids, pcts):
                chart_rows.append({"Team": tm, "GW_Points": float(mid), "Probability_%": float(pct)})
        dist_df = pd.DataFrame(chart_rows)
        dist_chart = (
            alt.Chart(dist_df)
            .mark_line(interpolate="monotone", strokeWidth=2.4)
            .encode(
                x=alt.X("GW_Points:Q", title=f"Simulated GW {next_gw} Points"),
                y=alt.Y("Probability_%:Q", title="Probability (%)"),
                color=alt.Color("Team:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Team", "GW_Points", alt.Tooltip("Probability_%:Q", format=".1f")],
            )
            .properties(height=300, title=f"GW {next_gw} Simulated Score Distribution")
        )
        st.altair_chart(dist_chart, use_container_width=True)

    if not state["market_df"].empty:
        with st.expander(f"GW {next_gw} Bookmaker Implied Goals & Clean Sheet Odds", expanded=False):
            st.dataframe(state["market_df"].round(2), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 3: WAIVERS, MULTI-MOVE QUEUE SIMULATOR, ROTATIONS & SNIPE RADAR
# =============================================================================
with tab_waivers:
    order_str = " → ".join([f"**#{i + 1} {t}**" if t == my_team else f"#{i + 1} {t}" for i, t in enumerate(ws["waiver_order"])])
    st.markdown(f"**Waiver Priority ({ws['order_src']}):** {order_str}")
    st.caption("Adjust **Protect Players** and **ROS Drop Guard** sliders in the left sidebar — changes update both this tab and your Action Plan.")

    if ws.get("best_2move"):
        b2 = ws["best_2move"]
        st.success(
            f"**Best 2-Move Waiver Sequence:** Claim #1 **{b2['claim_1']['Add_FA']}** (Drop {b2['claim_1']['Drop']}) "
            f"→ Claim #2 **{b2['claim_2']['Add_FA']}** (Drop {b2['claim_2']['Drop']}) | "
            f"Combined: **+{b2['combined_4gw_gain']:.2f} 4-GW XI pts** (ROS Δ: {b2['combined_ros_delta']:+.2f}/GW)"
        )

    st.subheader(f"Top Waiver Targets — Priority & Round-2 Survival (GW {gws_4[0]}–{gws_4[-1]})")
    if not ws["priority_df"].empty:
        st.dataframe(
            ws["priority_df"].drop(columns=["Drop_ID", "Add_ID"]).round(2),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No Free Agent beats your ROS-guarded 4-GW Starting XI thresholds right now.")

    with st.expander("View All Qualifying Drop/Add Combinations (Top 18)", expanded=False):
        if not ws["waivers_df"].empty:
            st.dataframe(ws["waivers_df"].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("No qualifying moves.")

    # Multi-Move Waiver Queue Simulator
    st.divider()
    st.subheader("Multi-Move Waiver Queue Simulator (Chain 1–3 Claims)")
    st.caption("Test multiple simultaneous waiver claims to see their combined 4-GW / 6-GW XI gain and Monte Carlo Top-Score% jump.")

    df_all = state["df"]
    my_sq_w = df_all[df_all["Owner Name"] == my_team].sort_values(["Pos", "web_name"])
    fa_sq_w = df_all[(df_all["Owner Name"] == "Free Agent") & (df_all["Proj_6GW"] > 0)].sort_values("Proj_4GW", ascending=False).head(80)

    my_w_map = {f"{r['web_name']} ({r['Pos']} | {r['Team']} | ROS {r['ROS_Val']:.2f})": int(r["id"]) for _, r in my_sq_w.iterrows()}
    fa_w_map = {f"{r['web_name']} ({r['Pos']} | {r['Team']} | 4GW {r['Proj_4GW']:.1f} | {r['Return_Est']})": int(r["id"]) for _, r in fa_sq_w.iterrows()}

    n_claims = st.radio("Number of Chained Claims to Simulate", options=[1, 2, 3], horizontal=True, index=1)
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
            qm1.metric(f"GW {next_gw} XI Δ", f"{q_res['gw1_gain']:+.2f} pts")
            qm2.metric("4-GW XI Δ", f"{q_res['gain_4gw']:+.2f} pts")
            qm3.metric("6-GW XI Δ", f"{q_res['gain_6gw']:+.2f} pts")
            qm4.metric("Combined ROS Δ", f"{q_res['ros_delta']:+.2f}/GW")
            qm5.metric("Top-Score % Δ", f"{q_res['mc_top_delta']:+.1f}%")
            st.dataframe(q_res["weekly_df"].round(2), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Rival Waiver Snipe Radar")
    st.dataframe(ws["radar_df"], use_container_width=True, hide_index=True)

    if not ws["returning_fas_df"].empty:
        st.divider()
        st.subheader("Returning Injured / Suspended Free-Agent Stash Radar")
        st.caption("High-ROS Free Agents currently flagged (`i`/`d`/`s`) who may be worth stashing before rivals notice they are returning.")
        st.dataframe(ws["returning_fas_df"].round(2), use_container_width=True, hide_index=True)

    st.divider()
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        st.subheader(f"6-GW GKP Rotation Finder (GW {gws_6[0]}–{gws_6[-1]})")
        if not ws["gkp_rot_df"].empty:
            st.dataframe(ws["gkp_rot_df"].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("No goalkeeper data available.")

    with rcol2:
        st.subheader(f"6-GW DEF Rotation Finder (GW {gws_6[0]}–{gws_6[-1]})")
        if not ws["def_rot_df"].empty:
            st.dataframe(ws["def_rot_df"].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("All your defenders are currently protected.")


# =============================================================================
# TAB 4: 4-GW STARTING-XI TRADE FINDER & CUSTOM TRADE SANDBOX
# =============================================================================
with tab_trades:
    rivals_list = [t for t in league_teams if t != my_team]

    tc1, tc2, tc3, tc4, tc5 = st.columns([1.3, 1.0, 1.0, 1.0, 0.9])
    with tc1:
        target_rival = st.selectbox("Target Rival", options=["ALL"] + rivals_list)
    with tc2:
        min_xi_gain = st.slider("Min 4-GW XI Gain", min_value=0.0, max_value=5.0, value=0.75, step=0.25)
    with tc3:
        min_vorp_gain = st.slider("Min VORP Gain", min_value=-0.50, max_value=1.50, value=0.00, step=0.10)
    with tc4:
        min_rival_form = st.slider("Min Rival Form Gain", min_value=-2.0, max_value=2.0, value=-0.25, step=0.25)
    with tc5:
        healthy_only = st.toggle("Healthy/Doubtful Only", value=True)

    tf = engine.run_trade_finder(
        state=state,
        my_team=my_team,
        min_xi_gain=min_xi_gain,
        min_vorp_gain=min_vorp_gain,
        min_rival_form=min_rival_form,
        healthy_only=healthy_only,
        target_rival=target_rival,
    )

    st.subheader(f"True Win-Win XI Trades (Both Starting XIs Gain Over GW {gws_4[0]}–{gws_4[-1]})")
    if not tf["win_win"].empty:
        st.dataframe(tf["win_win"].head(10).round(2), use_container_width=True, hide_index=True)
    else:
        st.caption("No pure Win-Win 2-for-2 XI trades match the current sliders — try lowering Min 4-GW XI Gain or Min Rival Form Gain.")

    tcol1, tcol2 = st.columns([1.35, 1.0])
    with tcol1:
        st.subheader("Top 2-for-2 Packages (By Real 4-GW XI Gain)")
        if not tf["trades_2v2"].empty:
            st.dataframe(tf["trades_2v2"].head(15).round(2), use_container_width=True, hide_index=True)
        else:
            st.caption("No 2-for-2 packages matched.")

    with tcol2:
        st.subheader("Top 1-for-1 Steals")
        if not tf["trades_1v1"].empty:
            st.dataframe(tf["trades_1v1"].head(12).round(2), use_container_width=True, hide_index=True)
        else:
            st.caption("No 1-for-1 deals matched.")

    st.divider()
    st.subheader("Custom Trade Sandbox (Test Any Counteroffer Live)")
    sb1, sb2, sb3 = st.columns([1.0, 1.4, 1.4])
    my_sq = state["df"][state["df"]["Owner Name"] == my_team].sort_values(["Pos", "web_name"])

    with sb1:
        sb_rival = st.selectbox("Select Trade Partner", options=rivals_list, key="sb_rival")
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
            m3.metric("Your ROS Δ", f"{eval_res['ros_delta']:+.2f}/GW")
            m4.metric("Your VORP Δ", f"{eval_res['vorp_delta']:+.2f}")
            m5.metric("Rival Form Pitch", f"{eval_res['rival_form_delta']:+.2f}")

            if eval_res["verdict"].startswith("STRONG"):
                st.success(f"**Verdict:** {eval_res['verdict']}")
            elif eval_res["verdict"].startswith("DECLINE"):
                st.error(f"**Verdict:** {eval_res['verdict']}")
            else:
                st.info(f"**Verdict:** {eval_res['verdict']}")

            st.dataframe(eval_res["weekly_df"].round(2), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 5: EYE-TEST, xMins & INJURY RETURN EDITOR + GLASS-BOX BREAKDOWN
# =============================================================================
with tab_eye:
    st.subheader("Human-in-the-Loop Eye-Test, xMins & Injury Return Editor")
    st.caption(
        "Account for what trailing stats miss (press-conference leaks, new manager roles, eye-test form, or updated injury return timelines). "
        "Overrides propagate instantly into **Action Plan**, **Starting XI**, **Monte Carlo**, **Waivers**, and **Trades**."
    )

    scope_col1, scope_col2, scope_col3 = st.columns([1.2, 1.4, 1.0])
    with scope_col1:
        ed_scope = st.selectbox(
            "Players to Edit",
            options=["My Squad Only", "My Squad + Top Free Agents", "All Injured / Flagged Players", "All League Rostered Players"],
        )
    with scope_col2:
        ed_search = st.text_input("Filter Editor by Player or Team", value="", key="ed_search")
    with scope_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Reset All Overrides", use_container_width=True):
            st.session_state["user_overrides"] = {}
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

    # Populate editable table with current overrides
    ed_rows = []
    for _, r in sub_ed.iterrows():
        pid = int(r["id"])
        ov = active_overrides.get(pid, {})
        ed_rows.append({
            "ID": pid,
            "Player": r["web_name"],
            "Pos": r["Pos"],
            "Team": r["Team"],
            "Owner": r["Owner Name"],
            "Status": r["status"],
            "Auto_Return": r["Return_Est"],
            "Auto_xMins": round(float(r["Exp_Mins_GW1"]), 1),
            "Override_xMins": float(ov["xmins"]) if ov.get("xmins") is not None else np.nan,
            "Return_GW": int(ov["return_gw"]) if ov.get("return_gw") is not None else np.nan,
            "Eye_Test_%": float(ov.get("eye_pct", 0.0) or 0.0),
            "Note": str(ov.get("note", "") or ""),
            "News": str(r["news"] or ""),
        })

    ed_df = pd.DataFrame(ed_rows)
    edited_df = st.data_editor(
        ed_df,
        use_container_width=True,
        hide_index=True,
        disabled=["ID", "Player", "Pos", "Team", "Owner", "Status", "Auto_Return", "Auto_xMins", "News"],
        column_config={
            "ID": st.column_config.NumberColumn("ID", width="small"),
            "Override_xMins": st.column_config.NumberColumn(
                "Override xMins (0-90)", min_value=0, max_value=90, step=5,
                help="Leave blank to use model xMins. Set 0 to rule out for GW1, or 60-90 to override rotation.",
            ),
            "Return_GW": st.column_config.NumberColumn(
                "Override Return GW", min_value=next_gw, max_value=99, step=1,
                help=f"Set exact return Gameweek (e.g. {next_gw + 1}). Use 99 if out for 6+ weeks.",
            ),
            "Eye_Test_%": st.column_config.NumberColumn(
                "Eye-Test % (-15 to +15)", min_value=-15.0, max_value=15.0, step=2.5,
                help="Bounded tactical/eye-test multiplier (-15% to +15%).",
            ),
        },
        key=f"eye_editor_{ed_scope}",
    )

    btn_c1, btn_c2, btn_c3 = st.columns([1.2, 1.2, 1.6])
    with btn_c1:
        if st.button("Apply Overrides Live", type="primary", use_container_width=True):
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
            st.rerun()

    with btn_c2:
        if active_overrides:
            ov_export_rows = [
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
            csv_bytes = pd.DataFrame(ov_export_rows).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Overrides CSV",
                data=csv_bytes,
                file_name=f"fpl_overrides_gw{next_gw}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with btn_c3:
        up_csv = st.file_uploader("Import Saved Overrides CSV", type=["csv"], label_visibility="collapsed")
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
                st.success(f"Loaded {len(loaded_ov)} overrides!")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

    # Glass-Box Point-by-Point Player Breakdown
    st.divider()
    st.subheader("Glass-Box Player Breakdown (Inspect Why the Model Projects What It Does)")
    gb_pool = state["df"][(state["df"]["Owner Name"] != "Free Agent") | (state["df"]["Proj_6GW"] >= 8.0)].sort_values(
        ["Owner Name", "Proj_4GW"], ascending=[True, False]
    )
    gb_map = {
        f"{r['web_name']} ({r['Pos']} | {r['Team']} | {r['Owner Name']} | GW{next_gw}: {r['GW1_Proj']:.2f})": int(r["id"])
        for _, r in gb_pool.iterrows()
    }
    sel_gb = st.selectbox("Select Any Player to Inspect", options=list(gb_map.keys()))
    if sel_gb:
        g_pid = gb_map[sel_gb]
        bd = state["p_gw1_breakdown"][g_pid]
        meta = state["p_meta"][g_pid]

        gm1, gm2, gm3, gm4, gm5 = st.columns(5)
        gm1.metric(f"GW {next_gw} Ensemble", f"{bd['Ensemble_GW1']:.2f} pts")
        gm2.metric("V1 / V2.5 Split", f"{bd['V1_GW1']:.2f} / {bd['V25_GW1']:.2f}")
        gm3.metric("Expected Mins", f"{bd['Exp_Mins_GW1']:.0f} min")
        gm4.metric("Return Status", bd["Return_Est"])
        gm5.metric("Price / Past PPG", f"£{bd['Price']:.1f}m / {bd['Past_PPG']:.2f}")

        if bd["Set_Pieces"] or bd["News"] or bd["Note"]:
            info_parts = []
            if bd["Set_Pieces"]:
                info_parts.append(f"**Set Pieces:** {bd['Set_Pieces']}")
            if bd["News"]:
                info_parts.append(f"**FPL News:** {bd['News']}")
            if bd["Note"]:
                info_parts.append(f"**Your Note:** {bd['Note']}")
            st.info("  |  ".join(info_parts))

        gc1, gc2 = st.columns(2)
        with gc1:
            comp_df = pd.DataFrame([
                {"Component": k, "Expected_Pts": float(bd[k])}
                for k in ["App", "Goals", "Assists", "Clean_Sheet", "GC_Pen", "Saves", "DefCon", "Bonus", "Cards"]
                if abs(float(bd[k])) > 0.005
            ])
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("Expected_Pts:Q", title=f"GW {next_gw} Expected Points Contribution"),
                    y=alt.Y("Component:N", sort="-x", title=None),
                    color=alt.condition(alt.datum.Expected_Pts >= 0, alt.value("#10b981"), alt.value("#ef4444")),
                    tooltip=["Component", alt.Tooltip("Expected_Pts:Q", format="+.2f")],
                )
                .properties(height=270, title=f"GW {next_gw} Component Split — {meta['display_name']}")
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
                .properties(height=270, title=f"6-GW Projection & Return Ramp (GW {gws_6[0]}–{gws_6[-1]})")
            )
            st.altair_chart(traj_chart, use_container_width=True)


# =============================================================================
# TAB 6: POWER RANKINGS, 6-GW SPLIT FIXTURE TICKER & FULL PLAYER EXPLORER
# =============================================================================
with tab_power:
    pcol1, pcol2 = st.columns([1.45, 1.0])
    with pcol1:
        st.subheader("League Power Rankings & Positional VORP Heat Map")
        vorp_cols = ["GKP_VORP", "DEF_VORP", "MID_VORP", "FWD_VORP", "Total_VORP"]
        styled_pr = pr_df.style.format(precision=2).background_gradient(
            subset=vorp_cols, cmap="RdYlGn", vmin=-1.5, vmax=1.5
        )
        st.dataframe(styled_pr, use_container_width=True, hide_index=True)

    with pcol2:
        st.subheader(f"4-GW Optimal XI Race (GW {gws_4[0]}–{gws_4[-1]})")
        pr_chart = (
            alt.Chart(pr_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Proj_4GW_XI:Q", title="Projected 4-GW Starting XI Points"),
                y=alt.Y("Team:N", sort="-x", title=None),
                color=alt.condition(
                    alt.datum.Team == my_team,
                    alt.value("#10b981"),
                    alt.value("#3b82f6"),
                ),
                tooltip=["Team", alt.Tooltip("Proj_4GW_XI:Q", format=".2f"), alt.Tooltip("Avg_Per_GW:Q", format=".2f")],
            )
            .properties(height=250)
        )
        st.altair_chart(pr_chart, use_container_width=True)

    st.divider()
    st.subheader(f"6-GW Split Fixture Ticker (GW {gws_6[0]}–{gws_6[-1]})")
    tick_mode = st.radio(
        "Fixture Difficulty Lens (Higher Ease = Better Schedule)",
        options=["Attack", "Defense", "Combined"],
        horizontal=True,
    )
    ticker_df = engine.compute_fixture_ticker(state, mode=tick_mode)
    styled_ticker = ticker_df.style.format({"Next4_Ease": "{:.2f}", "Next6_Ease": "{:.2f}"}).background_gradient(
        subset=["Next4_Ease", "Next6_Ease"], cmap="RdYlGn", vmin=0.80, vmax=1.22
    )
    st.dataframe(styled_ticker, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Full Player Explorer & Buy-Low / Sell-High Scanner")
    ec1, ec2, ec3, ec4, ec5 = st.columns([1.2, 1.0, 0.9, 1.1, 1.2])
    with ec1:
        owner_filter = st.multiselect("Owner", options=["Free Agent"] + league_teams, default=["Free Agent", my_team])
    with ec2:
        pos_filter = st.multiselect("Position", options=["GKP", "DEF", "MID", "FWD"], default=["GKP", "DEF", "MID", "FWD"])
    with ec3:
        status_filter = st.multiselect("Status", options=["a", "d", "i", "s", "u"], default=["a", "d", "i", "s"])
    with ec4:
        sort_col = st.selectbox("Sort By", options=["Proj_4GW", "GW1_Proj", "Proj_6GW", "VORP", "ROS_Val", "Luck_Gap", "Roll5_xPts"])
    with ec5:
        search_q = st.text_input("Search Player / Team", value="")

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
    exp_cols = [
        "web_name", "Pos", "Team", "Owner Name", "status", "Return_Est", "Set_Pieces",
        "GW1_Proj", "Proj_4GW", "Proj_6GW", "ROS_Val", "VORP", "Luck_Gap", "Fix4_Mult", "Override_Tag",
    ]
    st.dataframe(
        exp_df[exp_cols].sort_values(sort_col, ascending=asc).head(60).round(2),
        use_container_width=True,
        hide_index=True,
    )


# =============================================================================
# TAB 7: WALK-FORWARD BACKTEST DIAGNOSTICS
# =============================================================================
with tab_bt:
    bt = state["backtest"]
    st.caption(f"Strict Zero-Lookahead Walk-Forward Evaluation — {bt['split_info']}")

    if not bt["leaderboard"].empty:
        bcol1, bcol2 = st.columns([1.3, 1.0])
        with bcol1:
            st.subheader("Out-of-Sample Model Leaderboard")
            st.dataframe(bt["leaderboard"].round(3), use_container_width=True, hide_index=True)
        with bcol2:
            st.subheader("50/50 Ensemble Accuracy by Position")
            st.dataframe(bt["pos_accuracy"].round(3), use_container_width=True, hide_index=True)

        st.divider()
        p1, p2 = st.columns(2)
        with p1:
            st.subheader("V1 Calibrated Weights")
            st.dataframe(bt["v1_params_df"].round(3), use_container_width=True, hide_index=True)
        with p2:
            st.subheader("V2.5 Component Ridge Weights")
            st.dataframe(bt["ridge_coefs_df"].round(3), use_container_width=True, hide_index=True)
    else:
        st.info(bt["split_info"])

    st.divider()
    st.subheader("Live Home/Away Team xG & xGC Strength Ratings")
    st.caption("Attack > 1.00 = stronger than league average | Def_Leak < 1.00 = stingier defense than league average")
    st.dataframe(state["team_ratings_df"].round(3), use_container_width=True, hide_index=True)
