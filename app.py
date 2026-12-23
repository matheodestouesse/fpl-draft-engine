"""
FPL Draft Analytics — Production Streamlit Web App (v2.6)
---------------------------------------------------------
Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    Push `app.py`, `engine.py`, and `requirements.txt` to GitHub and connect at share.streamlit.io
"""

from __future__ import annotations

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
            background: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "user_overrides" not in st.session_state:
    st.session_state["user_overrides"] = {}


# =============================================================================
# CACHED DATA LOADER
# =============================================================================
@st.cache_data(ttl=1800, show_spinner="Pulling live FPL Draft API data & training 50/50 ensemble...")
def load_engine_state(league_id: int, odds_api_key: str, market_weight: float):
    return engine.build_engine_state(
        league_id=league_id,
        odds_api_key=odds_api_key.strip() or None,
        market_weight=market_weight,
    )


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
with st.sidebar:
    st.title("⚽ FPL Draft Engine")
    st.caption("v2.6 • 50/50 Ensemble + Eye-Test Layer")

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
            help="Weight placed on live bookmaker implied team goals vs. xG model for GW1.",
        )

    n_sims = st.select_slider(
        "Monte Carlo Simulations",
        options=[2000, 5000, 10000],
        value=5000,
    )

    if st.button("🔄 Refresh Live Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Load base state (cached) and layer active Eye-Test overrides non-destructively (<50ms)
try:
    base_state = load_engine_state(league_id, odds_api_key, market_weight)
except Exception as exc:
    st.error(f"Could not load FPL Draft League **{league_id}**. Verify the League ID and internet connection.\n\nDetails: `{exc}`")
    st.stop()

state = engine.apply_overrides(base_state, st.session_state["user_overrides"])
n_active_ov = len(state.get("active_overrides", {}))

league_teams = state["league_teams"]
default_team_idx = league_teams.index("Matheo the goat") if "Matheo the goat" in league_teams else 0

with st.sidebar:
    my_team = st.selectbox("Your Team", options=league_teams, index=default_team_idx)
    st.divider()
    scoring_label = "Head-to-Head (H2H)" if state["scoring_mode"] == "h" else "Classic (Total Points)"
    st.markdown(f"**Next Gameweek:** GW {state['next_gw']}")
    st.markdown(f"**League Format:** {scoring_label}")
    st.markdown(f"**Odds Anchor:** {state['odds_status']}")
    st.markdown(f"**Eye-Test Overrides:** `{n_active_ov}` active")
    if n_active_ov > 0:
        if st.button("Clear All Overrides", use_container_width=True):
            st.session_state["user_overrides"] = {}
            st.rerun()


# =============================================================================
# HEADER & STATUS PILLS
# =============================================================================
next_gw = state["next_gw"]
gws_4 = state["gws_4"]
gws_6 = state["gws_6"]

st.markdown(f"### FPL Draft Command Center — **{my_team}** (GW {next_gw})")
odds_pill_cls = "status-pill status-pill-green" if state["odds_status"].startswith("Active") else "status-pill"
ov_pill = (
    f'<span class="status-pill status-pill-amber">✎ {n_active_ov} Eye-Test Override{"s" if n_active_ov != 1 else ""} Active</span>'
    if n_active_ov > 0 else ""
)
st.markdown(
    f'<span class="status-pill">GW {next_gw} Live</span>'
    f'<span class="status-pill">50/50 V1 + V2.5 Ensemble</span>'
    f'<span class="status-pill">Correlated Match Monte Carlo</span>'
    f'<span class="{odds_pill_cls}">Odds: {state["odds_status"]}</span>'
    f"{ov_pill}",
    unsafe_allow_html=True,
)

# Precompute default waiver & trade brief for the top Executive Action Plan
default_waivers_brief = engine.run_waiver_suite(state, my_team)
default_trades_brief = engine.run_trade_finder(state, my_team)
action_plan = engine.build_weekly_action_plan(state, my_team, default_waivers_brief, default_trades_brief)

with st.expander(f"⚡ GW {next_gw} Deadline Action Brief (Injuries, #1 Waiver, #1 Trade & Set-Piece FAs)", expanded=True):
    ap1, ap2 = st.columns([1.25, 1.0])
    with ap1:
        st.markdown(f"**🎯 #1 Waiver Move:** {action_plan['top_waiver'] or 'Hold current roster — no ROS-guarded upgrade found.'}")
        st.markdown(f"**🤝 #1 Trade Angle:** {action_plan['top_trade'] or 'No high-conviction trade under default sliders.'}")
        if not action_plan["pen_fas_df"].empty:
            st.caption("Available **#1 Penalty Takers (PEN#1)** on the Waiver Wire:")
            st.dataframe(action_plan["pen_fas_df"].round(2), use_container_width=True, hide_index=True)
    with ap2:
        if not action_plan["flagged_df"].empty:
            st.caption("Your Squad Injury / Suspension Alerts (Live FPL News):")
            st.dataframe(
                action_plan["flagged_df"].rename(columns={"Display_Name": "Player", "Return_Info": "Est_Return", "news": "Official_News"}),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("All 15 players in your squad are currently marked fully available ('a').")

tab_xi, tab_waivers, tab_trades, tab_eye, tab_ticker, tab_bt = st.tabs([
    "📋 Starting XI & Sim",
    "🎯 Waivers & Queue",
    "🤝 Trade Finder",
    "👁️ Eye Test & Glass-Box",
    "🗓️ Fixtures & Explorer",
    "🧪 Backtest",
])


# =============================================================================
# TAB 1: STARTING XI & CORRELATED MATCHUP SIMULATOR
# =============================================================================
with tab_xi:
    my_xi, my_bench, my_form, my_pts = engine.optimize_lineup(state, my_team)
    _, _, _, raw_pts = engine.optimize_lineup(base_state, my_team)
    mc = engine.run_correlated_monte_carlo(state, my_team, n_sims=n_sims)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Optimal Formation", my_form)
    xi_delta_str = f"{my_pts - raw_pts:+.2f} vs raw" if abs(my_pts - raw_pts) >= 0.01 else None
    c2.metric(f"GW {next_gw} Projected XI", f"{my_pts:.2f} pts", delta=xi_delta_str)
    if mc["is_h2h"] and mc["h2h_win_pct"] is not None:
        c3.metric(f"Win % vs. {mc['h2h_opp']}", f"{mc['h2h_win_pct']:.1f}%")
    else:
        c3.metric("League Top-Score %", f"{mc['my_top_score_pct']:.1f}%")
    c4.metric("Floor (P10) / Ceil (P90)", f"{mc['my_floor']:.1f} / {mc['my_ceil']:.1f}")

    st.info(f"**Tactical Stance:** {mc['stance']}")

    col_xi, col_bench = st.columns([1.75, 1.0])
    xi_display_cols = [
        "Display_Name", "Pos", "Team", "status", "Set_Pieces", "xMins",
        "GW1_Proj", "Fix1_Mult", "Proj_4GW", "ROS_Val", "VORP", "Luck_Gap",
    ]

    with col_xi:
        st.subheader(f"Optimal Starting XI (GW {next_gw})")
        st.dataframe(
            my_xi[xi_display_cols].rename(columns={
                "Display_Name": "Player", "Set_Pieces": "Duties",
                "GW1_Proj": f"GW{next_gw}_Proj", "Fix1_Mult": "Fix1",
                "Proj_4GW": "4GW_Pts", "ROS_Val": "ROS",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    with col_bench:
        st.subheader("Bench Order (Auto-Sub Priority)")
        bench_show = my_bench[["Display_Name", "Pos", "Team", "status", "Return_Info", "GW1_Proj", "Proj_4GW", "ROS_Val"]].copy()
        bench_show.insert(0, "Slot", ["GKP Sub"] + [f"Sub #{i}" for i in range(1, len(bench_show))])
        st.dataframe(
            bench_show.rename(columns={
                "Display_Name": "Player", "Return_Info": "Status_Note",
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
# TAB 2: WAIVERS, ROS GUARD, MULTI-MOVE QUEUE SIMULATOR & SNIPE RADAR
# =============================================================================
with tab_waivers:
    my_roster_names = sorted(state["df"].loc[state["df"]["Owner Name"] == my_team, "web_name"].tolist())

    wc1, wc2, wc3, wc4 = st.columns([2.2, 1.0, 1.0, 1.0])
    with wc1:
        protect_players = st.multiselect(
            "Protect Players (Never Suggest Dropping)",
            options=my_roster_names,
            default=[],
            help="Lock core players you refuse to drop regardless of short-term fixture dips.",
        )
    with wc2:
        enable_ros_guard = st.toggle("Enable ROS Drop Guard", value=True)
        protect_inj_xpts = st.number_input("Protect Injured >= ROS", min_value=0.0, max_value=6.0, value=3.2, step=0.2)
    with wc3:
        ros_weight = st.slider("ROS Blend Weight", min_value=0.0, max_value=5.0, value=2.5, step=0.5)
    with wc4:
        max_ros_down = st.slider("Max ROS Downgrade", min_value=0.0, max_value=1.5, value=0.50, step=0.10)

    ws = engine.run_waiver_suite(
        state=state,
        my_team=my_team,
        protect_players=protect_players,
        protect_injured_min_xpts=protect_inj_xpts,
        enable_ros_guard=enable_ros_guard,
        ros_weight=ros_weight,
        max_ros_downgrade=max_ros_down,
    )

    order_str = " → ".join([f"**#{i + 1} {t}**" if t == my_team else f"#{i + 1} {t}" for i, t in enumerate(ws["waiver_order"])])
    st.markdown(f"**Waiver Priority ({ws['order_src']}):** {order_str}")

    st.subheader(f"Top Waiver Targets — Priority & Round-2 Survival (GW {gws_4[0]}–{gws_4[-1]})")
    if not ws["priority_df"].empty:
        st.dataframe(ws["priority_df"].round(2), use_container_width=True, hide_index=True)
    else:
        st.success("No healthy Free Agent beats your ROS-guarded 4-GW Starting XI thresholds right now.")

    with st.expander("View All Qualifying Drop/Add Combinations (Top 15)", expanded=False):
        if not ws["waivers_df"].empty:
            st.dataframe(ws["waivers_df"].round(2), use_container_width=True, hide_index=True)
        else:
            st.write("No qualifying moves.")

    # --- MULTI-MOVE WAIVER QUEUE SIMULATOR ---
    st.divider()
    st.subheader("📦 Multi-Move Waiver Queue Simulator (Chain 1–3 Claims)")
    st.caption("Test combining multiple waiver claims (e.g., Claim #1 MID + Claim #2 DEF) to see your exact combined 4-GW XI & Correlated Monte Carlo jump.")

    df_all = state["df"]
    my_sq_w = df_all[df_all["Owner Name"] == my_team].sort_values(["Pos", "Proj_4GW"])
    fa_pool_w = df_all[(df_all["Owner Name"] == "Free Agent") & (df_all["status"].isin(["a", "d"]))].sort_values("Proj_4GW", ascending=False)

    drop_opts = ["(None)"] + [
        f"{r['Display_Name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})" for _, r in my_sq_w.iterrows()
    ]
    drop_id_map = {
        f"{r['Display_Name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})": int(r["id"])
        for _, r in my_sq_w.iterrows()
    }
    fa_by_pos_opts = {}
    fa_id_map = {}
    for p_name in ["GKP", "DEF", "MID", "FWD"]:
        sub_fa = fa_pool_w[fa_pool_w["Pos"] == p_name].head(35)
        labels = []
        for _, r in sub_fa.iterrows():
            sp_tag = f" [{r['Set_Pieces']}]" if r["Set_Pieces"] else ""
            lbl = f"{r['Display_Name']} ({r['Team']}{sp_tag} | 4GW: {r['Proj_4GW']:.1f} | ROS: {r['ROS_Val']:.2f})"
            labels.append(lbl)
            fa_id_map[lbl] = int(r["id"])
        fa_by_pos_opts[p_name] = ["(Select Free Agent)"] + labels

    queued_moves = []
    for slot in range(1, 4):
        qc1, qc2 = st.columns(2)
        with qc1:
            d_lbl = st.selectbox(f"Claim #{slot} — Drop", options=drop_opts, key=f"wq_drop_{slot}")
        if d_lbl != "(None)":
            d_pid = drop_id_map[d_lbl]
            d_pos = state["p_pos"][d_pid]
            with qc2:
                a_lbl = st.selectbox(f"Claim #{slot} — Add ({d_pos})", options=fa_by_pos_opts[d_pos], key=f"wq_add_{slot}")
            if a_lbl != "(Select Free Agent)":
                queued_moves.append((d_pid, fa_id_map[a_lbl]))
        else:
            with qc2:
                st.selectbox(f"Claim #{slot} — Add", options=["(Select a Drop player first)"], disabled=True, key=f"wq_add_dis_{slot}")

    if queued_moves:
        qres = engine.simulate_waiver_queue(state, my_team, queued_moves, n_sims=min(3000, n_sims))
        if not qres["valid"]:
            st.warning(qres["error"])
        else:
            qm1, qm2, qm3, qm4, qm5 = st.columns(5)
            qm1.metric("Combined 4-GW XI Δ", f"{qres['total_4gw_delta']:+.2f} pts")
            qm2.metric(f"GW {next_gw} XI Δ", f"{qres['gw1_delta']:+.2f} pts")
            qm3.metric("Combined ROS Δ", f"{qres['ros_delta']:+.2f}/GW")
            if qres["mc_h2h_delta"] is not None:
                qm4.metric("H2H Win% Δ", f"{qres['mc_h2h_delta']:+.1f}%")
            else:
                qm4.metric("Top-Score% Δ", f"{qres['mc_top_delta']:+.1f}%")
            qm5.metric("New Formation", qres["new_form"])

            qcol1, qcol2 = st.columns([1.25, 1.0])
            with qcol1:
                st.dataframe(qres["steps_df"].round(2), use_container_width=True, hide_index=True)
            with qcol2:
                st.dataframe(qres["weekly_df"].round(2), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Rival Waiver Snipe Radar")
    st.dataframe(ws["radar_df"], use_container_width=True, hide_index=True)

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
# TAB 3: 4-GW STARTING-XI TRADE FINDER & CUSTOM TRADE SANDBOX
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

    my_opt_map = {f"{r['Display_Name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})": int(r["id"]) for _, r in my_sq.iterrows()}
    rv_opt_map = {f"{r['Display_Name']} ({r['Pos']} | {r['Team']} | 4GW: {r['Proj_4GW']:.1f})": int(r["id"]) for _, r in rv_sq.iterrows()}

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
# TAB 4: EYE-TEST OVERRIDE EDITOR, GLASS-BOX BREAKDOWN & ACCURACY TRACKER
# =============================================================================
with tab_eye:
    st.subheader("👁️ Structured Eye-Test & Press-Conference Override Editor")
    st.caption(
        "Adjust **Expected Minutes (`xMins`, 0–90)** for presser/rotation news or apply a bounded **±15% Role/Eye-Test Nudge**. "
        "The engine recalculates all 9 scoring buckets cleanly and flags overridden players with `✎` across every tab."
    )

    ov_scope_col1, ov_scope_col2 = st.columns([1.2, 1.8])
    with ov_scope_col1:
        ov_scope = st.selectbox(
            "Player Pool to Edit",
            options=["Your Squad", "Top 25 Free Agents", "All League Rostered", "Custom Search"],
        )
    with ov_scope_col2:
        ov_search = st.text_input("Filter by Player or Team Name (Optional)", value="", key="ov_search")

    edit_pool = base_state["df"].copy()
    if ov_scope == "Your Squad":
        edit_pool = edit_pool[edit_pool["Owner Name"] == my_team]
    elif ov_scope == "Top 25 Free Agents":
        edit_pool = edit_pool[(edit_pool["Owner Name"] == "Free Agent") & (edit_pool["status"].isin(["a", "d"]))].sort_values("Proj_4GW", ascending=False).head(25)
    elif ov_scope == "All League Rostered":
        edit_pool = edit_pool[edit_pool["Owner Name"] != "Free Agent"]

    if ov_search.strip():
        q = ov_search.strip().lower()
        edit_pool = edit_pool[
            edit_pool["web_name"].str.lower().str.contains(q, na=False)
            | edit_pool["Team"].str.lower().str.contains(q, na=False)
        ]

    edit_pool = edit_pool.sort_values(["Pos", "Proj_4GW"], ascending=[True, False]).head(60)
    curr_ov = st.session_state["user_overrides"]

    ed_rows = []
    for _, r in edit_pool.iterrows():
        pid = int(r["id"])
        existing = curr_ov.get(pid, {})
        cur_meta = state["p_meta"][pid]
        ed_rows.append({
            "id": pid,
            "Player": str(r["web_name"]),
            "Pos": str(r["Pos"]),
            "Team": str(r["Team"]),
            "Status": str(r["status"]),
            "Duties": str(r["Set_Pieces"]),
            "Model_xMins": round(float(r["Model_xMins"]), 0),
            "Your_xMins": round(float(existing["xmins"]) if existing.get("xmins") is not None else float(r["Model_xMins"]), 0),
            "Eye_Adj_%": float(existing.get("eye_adj_pct", 0.0)),
            "Apply_GW2_6": bool(existing.get("apply_to_horizon", True)),
            "Raw_GW1": round(float(r["Raw_GW1_Proj"]), 2),
            "Live_GW1": round(float(cur_meta["GW1_Proj"]), 2),
            "Note": str(existing.get("note", "")),
        })

    ed_df = pd.DataFrame(ed_rows)
    if not ed_df.empty:
        edited = st.data_editor(
            ed_df,
            key=f"eye_editor_{ov_scope}",
            use_container_width=True,
            hide_index=True,
            disabled=["id", "Player", "Pos", "Team", "Status", "Duties", "Model_xMins", "Raw_GW1", "Live_GW1"],
            column_config={
                "id": None,
                "Model_xMins": st.column_config.NumberColumn("Model xMins", format="%d min"),
                "Your_xMins": st.column_config.NumberColumn(
                    "Your xMins", min_value=0, max_value=90, step=5, format="%d min",
                    help="Override expected minutes (0-90) from pressers, UCL fatigue, or injury news.",
                ),
                "Eye_Adj_%": st.column_config.NumberColumn(
                    "Eye Adj %", min_value=-15.0, max_value=15.0, step=2.5, format="%+.1f%%",
                    help="Bounded ±15% role or eye-test adjustment.",
                ),
                "Apply_GW2_6": st.column_config.CheckboxColumn(
                    "GW2-6?", help="Checked = apply xMins change across GW2-6 too (e.g., tactical role change). Unchecked = GW1 only (e.g., 1-week rest).",
                ),
                "Note": st.column_config.TextColumn("Rationale", max_chars=80),
            },
        )

        btn_c1, btn_c2, _ = st.columns([1.1, 1.1, 2.5])
        with btn_c1:
            if st.button("✅ Apply Eye-Test Overrides", type="primary", use_container_width=True):
                updated_ov = dict(st.session_state["user_overrides"])
                for _, row_e in edited.iterrows():
                    pid = int(row_e["id"])
                    mod_xm = float(row_e["Model_xMins"])
                    usr_xm = float(row_e["Your_xMins"])
                    eye_p = float(row_e["Eye_Adj_%"])
                    xm_diff = abs(usr_xm - mod_xm) >= 1.0
                    eye_diff = abs(eye_p) >= 0.5
                    if xm_diff or eye_diff:
                        updated_ov[pid] = {
                            "xmins": usr_xm if xm_diff else None,
                            "eye_adj_pct": eye_p,
                            "apply_to_horizon": bool(row_e["Apply_GW2_6"]),
                            "note": str(row_e["Note"] or ""),
                        }
                    else:
                        updated_ov.pop(pid, None)
                st.session_state["user_overrides"] = updated_ov
                st.rerun()
        with btn_c2:
            if st.button("🗑️ Reset All Overrides", use_container_width=True):
                st.session_state["user_overrides"] = {}
                st.rerun()

    # --- GLASS-BOX PLAYER INSPECTOR ---
    st.divider()
    st.subheader("🔍 Glass-Box Player Breakdown (See Exactly *Why* the Model Projects a Score)")

    gb_pool = state["df"].sort_values(["Owner Name", "Proj_4GW"], ascending=[True, False])
    gb_opts = {
        f"{r['Display_Name']} ({r['Pos']} | {r['Team']} | {r['Owner Name']} | GW{next_gw}: {r['GW1_Proj']:.2f})": int(r["id"])
        for _, r in gb_pool.iterrows()
    }
    my_first_lbl = next((k for k in gb_opts if my_team in k), list(gb_opts.keys())[0])
    sel_gb_lbl = st.selectbox("Inspect Any Player", options=list(gb_opts.keys()), index=list(gb_opts.keys()).index(my_first_lbl))
    gb_pid = gb_opts[sel_gb_lbl]
    gb = engine.get_player_breakdown(state, gb_pid)
    gm = gb["meta"]

    gm1, gm2, gm3, gm4, gm5, gm6 = st.columns(6)
    gm1.metric(f"GW {next_gw} Final", f"{gm['GW1_Proj']:.2f} pts", delta=f"{gm['GW1_Proj'] - gm['Raw_GW1_Proj']:+.2f}" if gm["Is_Overridden"] else None)
    gm2.metric("4-GW Proj", f"{gm['Proj_4GW']:.2f} pts")
    gm3.metric("ROS Quality", f"{gm['ROS']:.2f}/GW")
    gm4.metric("xMins", f"{gm['xMins']:.0f} min")
    gm5.metric("Price / TSB%", f"£{gm['Price']:.1f}m / {gm['TSB_Pct']:.1f}%")
    gm6.metric("Prior PPG/90", f"{gm['Prior_PPG90']:.2f}" if gm["Prior_PPG90"] > 0 else "N/A")

    ctx_bits = [f"**Status:** `{gm['status']}` ({gm['Return_Info']})"]
    if gm["Set_Pieces"]:
        ctx_bits.append(f"**Set Pieces:** `{gm['Set_Pieces']}`")
    ctx_bits.append(f"**Luck Gap:** `{gm['Luck_Gap']:+.2f}`")
    if gm["news"]:
        ctx_bits.append(f"**Official News:** *{gm['news']}*")
    if gm["Override_Note"]:
        ctx_bits.append(f"**Your Note:** *{gm['Override_Note']}*")
    st.markdown(" &nbsp;|&nbsp; ".join(ctx_bits))

    gcol1, gcol2 = st.columns([1.25, 1.0])
    with gcol1:
        st.markdown(f"**GW {next_gw} Scoring Bucket Breakdown (Healthy Match Expectation)**")
        st.caption(
            f"V1 Calibrated: **{gb['v1_gw1_healthy']:.2f}** · "
            f"V2.5 Component Ridge: **{gb['r25_gw1_healthy']:.2f}** · "
            f"50/50 Ensemble: **{gb['ens_gw1_healthy']:.2f}**"
        )
        st.dataframe(gb["components_df"].round(3), use_container_width=True, hide_index=True)

    with gcol2:
        st.markdown(f"**Next 6 Gameweeks Schedule (GW {gws_6[0]}–{gws_6[-1]})**")
        st.dataframe(gb["schedule_df"].round(2), use_container_width=True, hide_index=True)

    # --- SEASON-LONG OVERRIDE ACCURACY TRACKER ---
    st.divider()
    st.subheader("📈 Season-Long Eye-Test Override Tracker (Prove Your Alpha)")
    st.caption("Save your weekly overrides to CSV (also lets you restore them after Streamlit sleeps), then upload past CSVs to grade Your Eye Test vs. the Raw 50/50 Ensemble against actual FPL scores.")

    tr1, tr2 = st.columns(2)
    with tr1:
        export_df = engine.export_override_log_df(state)
        if not export_df.empty:
            st.download_button(
                label=f"⬇️ Download GW {next_gw} Overrides Log (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"fpl_overrides_gw{next_gw}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.dataframe(export_df[["web_name", "raw_gw1_proj", "override_gw1_proj", "xmins_override", "eye_adj_pct", "note"]], use_container_width=True, hide_index=True)
        else:
            st.info("Apply at least one Eye-Test override above to export a GW override log.")

    with tr2:
        uploaded_files = st.file_uploader(
            "Upload Saved Override CSV(s) to Restore or Grade",
            type=["csv"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            loaded_dfs = []
            for uf in uploaded_files:
                try:
                    loaded_dfs.append(pd.read_csv(uf))
                except Exception:
                    pass
            if loaded_dfs:
                combined_log = pd.concat(loaded_dfs, ignore_index=True).drop_duplicates(subset=["gw", "player_id"], keep="last")
                # Allow restoring current-GW overrides directly into session state
                curr_gw_rows = combined_log[pd.to_numeric(combined_log["gw"], errors="coerce") == next_gw]
                if not curr_gw_rows.empty:
                    if st.button(f"📥 Restore {len(curr_gw_rows)} GW {next_gw} Override(s) into Live Editor", use_container_width=True):
                        restored = dict(st.session_state["user_overrides"])
                        for _, rr in curr_gw_rows.iterrows():
                            pid_r = int(rr["player_id"])
                            xm_r = pd.to_numeric(rr.get("xmins_override", np.nan), errors="coerce")
                            restored[pid_r] = {
                                "xmins": float(xm_r) if pd.notna(xm_r) else None,
                                "eye_adj_pct": float(pd.to_numeric(rr.get("eye_adj_pct", 0.0), errors="coerce") or 0.0),
                                "apply_to_horizon": bool(rr.get("apply_to_horizon", True)),
                                "note": str(rr.get("note", "") or ""),
                            }
                        st.session_state["user_overrides"] = restored
                        st.rerun()

                grade_out = engine.grade_override_history(state, combined_log)
                if grade_out["summary"] is not None:
                    gs = grade_out["summary"]
                    gm_a, gm_b, gm_c, gm_d = st.columns(4)
                    gm_a.metric("Graded Overrides", f"{gs['n_graded']}")
                    gm_b.metric("Raw Model RMSE", f"{gs['raw_rmse']:.3f}")
                    gm_c.metric("Your Override RMSE", f"{gs['your_rmse']:.3f}", delta=f"{gs['rmse_alpha']:+.3f} alpha")
                    gm_d.metric("Eye-Test Win Rate", f"{gs['win_rate_pct']:.1f}%")
                    st.dataframe(grade_out["graded_df"].round(2), use_container_width=True, hide_index=True)
                elif grade_out["pending_count"] > 0:
                    st.info(f"Loaded {grade_out['pending_count']} override(s) for upcoming gameweeks — they will auto-grade as soon as those matches finish.")


# =============================================================================
# TAB 5: 6-GW SPLIT FIXTURE TICKER, EARLY STASHES, POWER RANKINGS & EXPLORER
# =============================================================================
with tab_ticker:
    st.subheader(f"🗓️ 6-GW Split Fixture Ticker (GW {gws_6[0]}–{gws_6[-1]})")
    ticker_mode = st.radio(
        "Fixture Difficulty Lens (Zero-Lookahead xG/xGC Ratings)",
        options=["Attacking Ease (MID / FWD)", "Defensive Ease (GKP / DEF)"],
        horizontal=True,
    )
    tk = engine.build_fixture_ticker(state)
    is_att_tk = ticker_mode.startswith("Attacking")
    tk_labels = tk["att_labels"] if is_att_tk else tk["def_labels"]
    tk_scores = tk["att_scores"] if is_att_tk else tk["def_scores"]
    gw_cols_tk = [f"GW {g}" for g in gws_6]

    def _style_ticker_df(labels_df: pd.DataFrame, scores_df: pd.DataFrame):
        def _cell_color(val: float) -> str:
            if val >= 1.20:
                return "background-color: rgba(16, 185, 129, 0.35); color: inherit; font-weight: 600;"
            if val >= 1.07:
                return "background-color: rgba(16, 185, 129, 0.18); color: inherit;"
            if val <= 0.82:
                return "background-color: rgba(239, 68, 68, 0.35); color: inherit; font-weight: 600;"
            if val <= 0.93:
                return "background-color: rgba(239, 68, 68, 0.18); color: inherit;"
            return ""

        styles = pd.DataFrame("", index=labels_df.index, columns=labels_df.columns)
        for col in gw_cols_tk + ["Avg_4GW", "Avg_6GW"]:
            styles[col] = [_cell_color(float(v)) for v in scores_df[col].values]
        return labels_df.style.apply(lambda _: styles, axis=None).format({"Avg_4GW": "{:.2f}", "Avg_6GW": "{:.2f}"})

    st.caption("Green = Favorable fixture (> 1.07) | Red = Tough fixture (< 0.93) | Sorted best-to-worst by 6-GW average")
    st.dataframe(_style_ticker_df(tk_labels, tk_scores), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🔮 2-Week-Ahead Fixture Swing Stash Radar (Beat Rivals to Upcoming Runs)")
    st.caption("Healthy Free Agents with tough GW1–2 fixtures (ignored by rivals) whose GW3–6 schedule flips strongly green.")
    swing_df = engine.find_fixture_swing_stashes(state, top_n=12)
    if not swing_df.empty:
        st.dataframe(swing_df.round(2), use_container_width=True, hide_index=True)
    else:
        st.caption("No strong GW3–6 fixture-swing Free Agent stashes detected right now.")

    st.divider()
    pr_df = engine.compute_power_rankings(state)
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
    st.subheader("Full Player Explorer & Buy-Low / Sell-High Scanner")
    ec1, ec2, ec3, ec4, ec5 = st.columns([1.2, 1.0, 0.9, 1.1, 1.2])
    with ec1:
        owner_filter = st.multiselect("Owner", options=["Free Agent"] + league_teams, default=["Free Agent", my_team])
    with ec2:
        pos_filter = st.multiselect("Position", options=["GKP", "DEF", "MID", "FWD"], default=["GKP", "DEF", "MID", "FWD"])
    with ec3:
        status_filter = st.multiselect("Status", options=["a", "d", "i", "s", "u"], default=["a", "d"])
    with ec4:
        sort_col = st.selectbox("Sort By", options=["Proj_4GW", "GW1_Proj", "VORP", "ROS_Val", "Luck_Gap", "Roll5_xPts", "Prior_PPG90"])
    with ec5:
        search_q = st.text_input("Search Player / Team / Duty", value="")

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
            | exp_df["Set_Pieces"].str.lower().str.contains(q, na=False)
        ]

    asc = sort_col == "Luck_Gap"
    exp_cols = [
        "Display_Name", "Pos", "Team", "Owner Name", "status", "Set_Pieces", "Price",
        "xMins", "GW1_Proj", "Proj_4GW", "ROS_Val", "VORP", "Prior_PPG90",
        "Luck_Gap", "Return_Info", "news",
    ]
    st.dataframe(
        exp_df[exp_cols].rename(columns={"Display_Name": "Player", "Set_Pieces": "Duties"}).sort_values(sort_col, ascending=asc).head(60).round(2),
        use_container_width=True,
        hide_index=True,
    )


# =============================================================================
# TAB 6: WALK-FORWARD BACKTEST DIAGNOSTICS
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
