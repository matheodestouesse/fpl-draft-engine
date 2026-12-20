"""
FPL Draft Analytics — Production Streamlit Web App
--------------------------------------------------
Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    Push `app.py`, `engine.py`, and `requirements.txt` to a GitHub repo and connect at share.streamlit.io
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
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        div[data-testid="stMetricValue"] { font-size: 1.55rem; }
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
    </style>
    """,
    unsafe_allow_html=True,
)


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
    st.caption("v2.5 • 50/50 Ensemble (V1 Calibrated + V2.5 Ridge)")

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
            help="Free tier gives 500 credits/month (2 credits per weekly refresh). Leave blank to use zero-lookahead xG/xGC ratings.",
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

# Load live engine state
try:
    state = load_engine_state(league_id, odds_api_key, market_weight)
except Exception as exc:
    st.error(f"Could not load FPL Draft League **{league_id}**. Verify the League ID and internet connection.\n\nDetails: `{exc}`")
    st.stop()

league_teams = state["league_teams"]
default_team_idx = league_teams.index("Matheo the goat") if "Matheo the goat" in league_teams else 0

with st.sidebar:
    my_team = st.selectbox("Your Team", options=league_teams, index=default_team_idx)
    st.divider()
    scoring_label = "Head-to-Head (H2H)" if state["scoring_mode"] == "h" else "Classic (Total Points)"
    st.markdown(f"**Next Gameweek:** GW {state['next_gw']}")
    st.markdown(f"**League Format:** {scoring_label}")
    st.markdown(f"**Odds Anchor:** {state['odds_status']}")


# =============================================================================
# HEADER & STATUS PILLS
# =============================================================================
next_gw = state["next_gw"]
gws_4 = state["gws_4"]
gws_6 = state["gws_6"]

st.markdown(f"### FPL Draft Command Center — **{my_team}** (GW {next_gw})")
odds_pill_cls = "status-pill status-pill-green" if state["odds_status"].startswith("Active") else "status-pill"
st.markdown(
    f'<span class="status-pill">GW {next_gw} Live</span>'
    f'<span class="status-pill">50/50 V1 + V2.5 Ensemble</span>'
    f'<span class="status-pill">Correlated Match Monte Carlo</span>'
    f'<span class="{odds_pill_cls}">Odds: {state["odds_status"]}</span>',
    unsafe_allow_html=True,
)

tab_xi, tab_waivers, tab_trades, tab_power, tab_bt = st.tabs([
    "📋 Starting XI & Matchup Sim",
    "🎯 Waivers & Snipe Radar",
    "🤝 Trade Finder & Sandbox",
    "📊 Power Rankings & Explorer",
    "🧪 Backtest Diagnostics",
])


# =============================================================================
# TAB 1: STARTING XI & CORRELATED MATCHUP SIMULATOR
# =============================================================================
with tab_xi:
    my_xi, my_bench, my_form, my_pts = engine.optimize_lineup(state, my_team)
    mc = engine.run_correlated_monte_carlo(state, my_team, n_sims=n_sims)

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
    xi_display_cols = ["web_name", "Pos", "Team", "status", "GW1_Proj", "Fix1_Mult", "Proj_4GW", "ROS_Val", "VORP", "Luck_Gap"]

    with col_xi:
        st.subheader(f"Optimal Starting XI (GW {next_gw})")
        st.dataframe(
            my_xi[xi_display_cols].rename(columns={
                "web_name": "Player", "GW1_Proj": f"GW{next_gw}_Proj",
                "Fix1_Mult": "Fix1", "Proj_4GW": "4GW_Pts", "ROS_Val": "ROS",
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )

    with col_bench:
        st.subheader("Bench Order (Auto-Sub Priority)")
        bench_show = my_bench[["web_name", "Pos", "Team", "status", "GW1_Proj", "Proj_4GW", "ROS_Val"]].copy()
        bench_show.insert(0, "Slot", ["GKP Sub"] + [f"Outfield #{i}" for i in range(1, len(bench_show))])
        st.dataframe(
            bench_show.rename(columns={
                "web_name": "Player", "GW1_Proj": f"GW{next_gw}_Proj", "Proj_4GW": "4GW_Pts", "ROS_Val": "ROS",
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
            st.dataframe(
                mc["h2h_df"].drop(columns=["Raw_Opp"]).round(1),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Classic Total-Points League Projection (teammates share exact simulated clean sheets)")
            st.dataframe(
                mc["classic_df"].drop(columns=["Raw_Team"]).round(1),
                use_container_width=True,
                hide_index=True,
            )

        if not mc["swap_df"].empty:
            st.markdown("**Bubble Starter vs. 1st Bench Sensitivity**")
            st.dataframe(mc["swap_df"].round(2), use_container_width=True, hide_index=True)

    with col_mc_chart:
        # Build clean smoothed binned distribution chart of simulated GW1 scores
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
# TAB 2: WAIVERS, ROS DROP GUARD, ROTATIONS & RIVAL SNIPE RADAR
# =============================================================================
with tab_waivers:
    my_roster_names = sorted(state["df"].loc[state["df"]["Owner Name"] == my_team, "web_name"].tolist())

    wc1, wc2, wc3, wc4 = st.columns([2.2, 1.0, 1.0, 1.0])
    with wc1:
        protect_players = st.multiselect(
            "Protect Players (Never Suggest Dropping)",
            options=my_roster_names,
            default=[],
            help="Click to lock core players you refuse to drop regardless of short-term fixture dips.",
        )
    with wc2:
        enable_ros_guard = st.toggle("Enable ROS Drop Guard", value=True)
        protect_inj_xpts = st.number_input("Protect Injured >= xPts", min_value=0.0, max_value=6.0, value=3.2, step=0.2)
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
    df_all = state["df"]
    my_sq = df_all[df_all["Owner Name"] == my_team].sort_values(["Pos", "web_name"])

    with sb1:
        sb_rival = st.selectbox("Select Trade Partner", options=rivals_list, key="sb_rival")
    rv_sq = df_all[df_all["Owner Name"] == sb_rival].sort_values(["Pos", "web_name"])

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
# TAB 4: LEAGUE POWER RANKINGS & FULL PLAYER EXPLORER
# =============================================================================
with tab_power:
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
        sort_col = st.selectbox("Sort By", options=["Proj_4GW", "GW1_Proj", "VORP", "ROS_Val", "Luck_Gap", "Roll5_xPts"])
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

    asc = sort_col == "Luck_Gap"  # Default Luck_Gap ascending to surface Buy-Low targets first
    exp_cols = [
        "web_name", "Pos", "Team", "Owner Name", "status", "minutes",
        "GW1_Proj", "Proj_4GW", "ROS_Val", "VORP", "Season_xPts", "Roll5_xPts",
        "form", "Luck_Gap", "Fix4_Mult",
    ]
    st.dataframe(
        exp_df[exp_cols].sort_values(sort_col, ascending=asc).head(50).round(2),
        use_container_width=True,
        hide_index=True,
    )


# =============================================================================
# TAB 5: WALK-FORWARD BACKTEST DIAGNOSTICS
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
