#!/usr/bin/env python3
"""Streamlit GUI for SMB Sports Console."""

from __future__ import annotations

import os
from typing import List, Optional

import streamlit as st

from sports_console import LEAGUES, build_event_for_gui, data_quality_score, lineup_impact_grade, monte_carlo, recommend_prop, run_model
from sports_sources import discover_covers_matchups


def _render_step_status(steps: List[str], current_idx: int) -> None:
    items = []
    for idx, label in enumerate(steps):
        if idx < current_idx:
            items.append(f"[done] {label}")
        elif idx == current_idx:
            items.append(f"[running] {label}")
        else:
            items.append(f"[pending] {label}")
    st.sidebar.markdown("**Progress**")
    for item in items:
        st.sidebar.write(item)


def _chart_histogram(values, title: str, xlabel: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(values, bins=40, color="#2E86AB", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    st.pyplot(fig, clear_figure=True)


def _chart_winprob(home: str, away: str, p_home: float, p_away: float):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar([home, away], [p_home, p_away], color=["#2E86AB", "#E27D60"])
    ax.set_ylim(0, 1)
    ax.set_title("Win Probability")
    st.pyplot(fig, clear_figure=True)


def _chart_implied_vs_model(p_model: float, odds_american: Optional[int]):
    import matplotlib.pyplot as plt

    if odds_american is None:
        return
    implied = 100 / (odds_american + 100) if odds_american > 0 else -odds_american / (-odds_american + 100)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Model", "Market"], [p_model, implied], color=["#3D405B", "#81B29A"])
    ax.set_ylim(0, 1)
    ax.set_title("Model vs Market Implied Prob")
    st.pyplot(fig, clear_figure=True)

def main() -> None:
    st.set_page_config(page_title="SMB Sports Analyzer", layout="wide")
    st.title("SMB Sports Analyzer")
    st.caption("Per-event analysis with scraping, league-specific models, Monte Carlo, and prop selection.")

    steps = ["Scrape", "Normalize", "Model", "Monte Carlo", "Prop Selection", "Best Price"]
    _render_step_status(steps, 0)

    if "matchups" not in st.session_state:
        st.session_state.matchups = []
    if "matchup_choice" not in st.session_state:
        st.session_state.matchup_choice = "-- Select --"

    with st.sidebar:
        league = st.selectbox("League", LEAGUES, index=0, key="league")
        load_matchups = st.button("Load Matchups")
        if load_matchups:
            with st.spinner("Loading matchups..."):
                st.session_state.matchups = discover_covers_matchups(league)
                st.session_state.matchup_choice = "-- Select --"
        matchup_labels = ["-- Select --"] + [
            f"{m['away']} @ {m['home']}" for m in st.session_state.matchups
        ]
        if st.session_state.matchup_choice not in matchup_labels:
            st.session_state.matchup_choice = "-- Select --"
        matchup_choice = st.selectbox(
            "Matchup (from Covers)",
            matchup_labels,
            key="matchup_choice",
        )

        event_id = st.text_input("Event ID (optional)")
        covers_url = st.text_input("Covers matchup URL (optional)")
        away = st.text_input("Away Team/Fighter")
        home = st.text_input("Home Team/Fighter")
        prop_pref = st.selectbox(
            "Prop Type",
            ["Auto", "Moneyline", "Spread", "Total", "Team Total", "Alternative Line"],
        )
        trials = st.slider("Monte Carlo trials", min_value=1000, max_value=50000, value=20000, step=1000)
        run_btn = st.button("Run Analysis", type="primary")

    status = st.status("Waiting for input...", expanded=True)
    progress = st.progress(0)

    if not run_btn:
        return

    if matchup_choice != "-- Select --":
        idx = matchup_labels.index(matchup_choice) - 1
        if idx >= 0:
            away = st.session_state.matchups[idx]["away"]
            home = st.session_state.matchups[idx]["home"]
            covers_url = st.session_state.matchups[idx]["url"]

    if not home or not away:
        st.error("Please enter both home and away teams/fighters, or choose a matchup.")
        return

    # Step 1: Scrape
    _render_step_status(steps, 0)
    status.update(label="Scraping sources...", state="running")
    progress.progress(10)
    event = build_event_for_gui(
        league=league,
        event_id=event_id,
        home=home,
        away=away,
        covers_matchup_url=covers_url or None,
    )

    # Step 2: Normalize
    _render_step_status(steps, 1)
    status.update(label="Normalizing data...", state="running")
    progress.progress(25)

    # Step 3: Model
    _render_step_status(steps, 2)
    status.update(label="Running league-specific model...", state="running")
    progress.progress(45)
    model = run_model(event)

    # Step 4: Monte Carlo
    _render_step_status(steps, 3)
    status.update(label="Running Monte Carlo simulation...", state="running")
    progress.progress(65)
    mc = monte_carlo(event, model, trials=trials, return_samples=True)

    # Step 5: Prop selection
    _render_step_status(steps, 4)
    status.update(label="Selecting optimal prop...", state="running")
    progress.progress(80)
    rec = recommend_prop(event, model, prop_preference=prop_pref if prop_pref != "Auto" else None)

    # Step 6: Best price
    _render_step_status(steps, 5)
    status.update(label="Finding best price...", state="running")
    progress.progress(90)
    # prices already embedded in event from scraping
    # (if available in sources)
    status.update(label="Done", state="complete")
    progress.progress(100)

    # Output layout
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Event Summary")
        st.write(f"League: {event.league}")
        st.write(f"Matchup: {event.away.name} @ {event.home.name}")
        st.write(f"Last Updated: {event.last_updated}")
        st.write(f"Data Quality Score: {data_quality_score(event):.0f}%")
        if event.odds.moneyline:
            st.write(f"Moneyline: {event.odds.moneyline}")
        if event.odds.spread:
            st.write(f"Spread: {event.odds.spread}")
        if event.odds.total is not None:
            st.write(f"Total: {event.odds.total}")

        st.subheader("Model Output")
        st.write(f"{event.home.name} win prob: {model.win_prob_home:.3f}")
        st.write(f"{event.away.name} win prob: {model.win_prob_away:.3f}")
        st.write(f"Expected margin: {model.expected_margin:.2f}")
        st.write(f"Expected total: {model.expected_total:.2f}")
        st.write(f"Confidence: {model.confidence:.2f}")
        _chart_winprob(event.home.name, event.away.name, model.win_prob_home, model.win_prob_away)

        st.subheader("Monte Carlo")
        st.write(f"Home win %: {mc['home_win_rate']:.3f}")
        st.write(f"Margin avg (std): {mc['margin_avg']:.2f} ({mc['margin_std']:.2f})")
        st.write(f"Total avg (std): {mc['total_avg']:.2f} ({mc['total_std']:.2f})")

        # Market comparison when moneyline is available
        ml_odds = None
        if event.odds.moneyline:
            ml_odds = event.odds.moneyline.get(event.home.name)
        _chart_implied_vs_model(model.win_prob_home, ml_odds)

    with right:
        st.subheader("Recommendation")
        st.write(f"Prop: {rec.prop}")
        st.write(f"Selection: {rec.selection}")
        st.write(f"Fair price (American): {rec.fair_price_american}")
        if rec.best_book:
            st.write(f"Best book: {rec.best_book} @ {rec.best_book_price}")
        else:
            st.write("Best book: Not found in scraped prices")

        st.subheader("Confidence")
        mc_conf = 2 * abs(mc["home_win_rate"] - 0.5)
        st.write(f"Monte Carlo confidence: {mc_conf:.2f}")
        st.write(f"Model confidence: {model.confidence:.2f}")

        st.subheader("Reasoning")
        st.write(f"League model: {event.league}")
        if event.home.offense_rating is not None and event.away.offense_rating is not None:
            st.write(
                f"Offense rating: {event.home.name} {event.home.offense_rating} vs {event.away.name} {event.away.offense_rating}"
            )
        if event.home.defense_rating is not None and event.away.defense_rating is not None:
            st.write(
                f"Defense rating: {event.home.name} {event.home.defense_rating} vs {event.away.name} {event.away.defense_rating}"
            )
        if event.home.pace is not None and event.away.pace is not None:
            st.write(f"Pace: {event.home.name} {event.home.pace} vs {event.away.name} {event.away.pace}")
        st.write(f"MC win rate: {mc['home_win_rate']:.3f}")
        impact = lineup_impact_grade(event)
        st.write(
            f"Lineup impact grade: {event.home.name} {impact['home_grade']} (score {impact['home_score']}) | "
            f"{event.away.name} {impact['away_grade']} (score {impact['away_score']})"
        )

        if event.notes:
            with st.expander("Data Diagnostics"):
                for note in event.notes:
                    st.write(note)

        if mc.get("margin_samples"):
            _chart_histogram(mc["margin_samples"], "Monte Carlo Margin Distribution", "Margin")
        if mc.get("total_samples"):
            _chart_histogram(mc["total_samples"], "Monte Carlo Total Distribution", "Total")


if __name__ == "__main__":
    main()
