
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="IPL Cricket Analytics",
    page_icon="🏏",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MATCH_PATH = BASE_DIR / "Cleaned_Dataset" / "matches_cleaned.csv"
DELIVERY_PATH = BASE_DIR / "Cleaned_Dataset" / "deliveries_cleaned.csv"

MODEL_PATH = BASE_DIR / "models" / "ipl_random_forest.pkl"
ENCODER_PATH = BASE_DIR / "models" / "feature_encoders.pkl"
TARGET_PATH = BASE_DIR / "models" / "target_encoder.pkl"


# =====================================================
# 2. CUSTOM DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #f8fafc;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    matches = pd.read_csv(MATCH_PATH)
    deliveries = pd.read_csv(DELIVERY_PATH)

    matches["season_year"] = (
        matches["season"]
        .astype(str)
        .str.extract(r"(\d{4})")[0]
    )

    matches["season_year"] = pd.to_numeric(
        matches["season_year"],
        errors="coerce"
    )

    deliveries["total_runs"] = (
        deliveries["runs_off_bat"].fillna(0)
        + deliveries["extras"].fillna(0)
    )

    return matches, deliveries


@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)
    target_encoder = joblib.load(TARGET_PATH)

    return model, encoders, target_encoder


# Load datasets

try:
    matches, deliveries = load_data()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🏏 IPL Analytics")
st.sidebar.caption("Cricket Analysis & Prediction")

page = st.sidebar.radio(
    "Choose Dashboard",
    [
        "Overview",
        "Match Predictor",
        "Team Analysis",
        "Player Analysis",
        "Season Records",
        "Data Explorer"
    ]
)

st.title("🏏 IPL Cricket Analytics Dashboard")

st.caption(
    "Explore IPL history, team performance and match predictions."
)


# =====================================================
# 5. OVERVIEW
# =====================================================

if page == "Overview":

    st.header("IPL Overview")

    total_matches = matches["match_id"].nunique()

    total_deliveries = len(deliveries)

    total_teams = pd.concat([
        matches["team1"],
        matches["team2"]
    ]).nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Matches",
        f"{total_matches:,}"
    )

    col2.metric(
        "Total Deliveries",
        f"{total_deliveries:,}"
    )

    col3.metric(
        "Total Teams",
        total_teams
    )

    st.divider()

    # Team Wins

    st.subheader("🏆 Team Wins")

    wins = (
        matches["winner"]
        .dropna()
        .value_counts()
        .reset_index()
    )

    wins.columns = ["Team", "Wins"]

    fig = px.bar(
        wins,
        x="Team",
        y="Wins",
        color="Wins",
        title="Total Wins by Team"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Matches by Season

    st.subheader("📈 Matches by Season")

    season_matches = (
        matches.dropna(subset=["season_year"])
        .groupby("season_year")["match_id"]
        .nunique()
        .reset_index(name="Matches")
    )

    fig = px.line(
        season_matches,
        x="season_year",
        y="Matches",
        markers=True,
        title="IPL Matches Across Seasons"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# 6. MATCH PREDICTOR
# =====================================================

elif page == "Match Predictor":

    st.header("🔮 IPL Match Prediction Analysis")

    st.info(
        "Enter match details to compare experimental "
        "historical model scores."
    )

    try:
        model, encoders, target_encoder = load_model()

    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.stop()

    teams = sorted(
        set(matches["team1"].dropna())
        | set(matches["team2"].dropna())
    )

    venues = sorted(
        matches["venue"].dropna().unique()
    )

    col1, col2 = st.columns(2)

    with col1:

        season_year = st.number_input(
            "Season Year",
            min_value=2008,
            max_value=2035,
            value=2027
        )

        team1 = st.selectbox(
            "Team 1",
            teams
        )

        available_teams = [
            t for t in teams if t != team1
        ]

        team2 = st.selectbox(
            "Team 2",
            available_teams
        )

        venue = st.selectbox(
            "Venue",
            venues
        )

    with col2:

        toss_winner = st.selectbox(
            "Toss Winner",
            [team1, team2]
        )

        toss_decision = st.selectbox(
            "Toss Decision",
            ["bat", "field"]
        )

    if st.button(
        "Compare Match Teams",
        type="primary"
    ):

        try:

            # Create match input

            new_match = pd.DataFrame({
                "season_year": [season_year],
                "team1": [team1],
                "team2": [team2],
                "venue": [venue],
                "toss_winner": [toss_winner],
                "toss_decision": [toss_decision]
            })

            # Encode categorical features

            categorical_columns = [
                "team1",
                "team2",
                "venue",
                "toss_winner",
                "toss_decision"
            ]

            for col in categorical_columns:

                new_match[col] = encoders[col].transform(
                    new_match[col].astype(str)
                )

            # Arrange feature columns

            if hasattr(model, "feature_names_in_"):

                feature_columns = list(
                    model.feature_names_in_
                )

            else:

                feature_columns = [
                    "season_year",
                    "team1",
                    "team2",
                    "venue",
                    "toss_winner",
                    "toss_decision"
                ]

            new_match = new_match[feature_columns]

            # Get model scores

            if not hasattr(model, "predict_proba"):

                st.error(
                    "The selected model does not support "
                    "prediction scores."
                )

                st.stop()

            probabilities = model.predict_proba(
                new_match
            )[0]

            team_names = target_encoder.inverse_transform(
                model.classes_
            )

            scores = pd.DataFrame({
                "Team": team_names,
                "Model Score": probabilities * 100
            })

            # Compare only selected teams

            selected_scores = scores[
                scores["Team"].isin([team1, team2])
            ].copy()

            if len(selected_scores) != 2:

                st.error(
                    "Selected team scores are unavailable "
                    "in the model output."
                )

            else:

                selected_scores = selected_scores.sort_values(
                    "Model Score",
                    ascending=False
                )

                team1_score = selected_scores.loc[
                    selected_scores["Team"] == team1,
                    "Model Score"
                ].iloc[0]

                team2_score = selected_scores.loc[
                    selected_scores["Team"] == team2,
                    "Model Score"
                ].iloc[0]

                st.divider()

                st.subheader(
                    "🏏 Selected Match Comparison"
                )

                score_col1, score_col2 = st.columns(2)

                score_col1.metric(
                    team1,
                    f"{team1_score:.2f}%"
                )

                score_col2.metric(
                    team2,
                    f"{team2_score:.2f}%"
                )

                # Higher model score

                if team1_score > team2_score:

                    highest_team = team1

                elif team2_score > team1_score:

                    highest_team = team2

                else:

                    highest_team = "Both teams have equal scores"

                st.success(
                    f"🏆 Higher model score: {highest_team}"
                )

                st.warning(
                    "Experimental model comparison only. "
                    "These are not calibrated real-world "
                    "winning probabilities and do not "
                    "guarantee the match result."
                )

                # Comparison chart

                st.subheader(
                    "Selected Teams - Model Score"
                )

                fig = px.bar(
                    selected_scores,
                    x="Team",
                    y="Model Score",
                    color="Team",
                    text_auto=".2f",
                    title="Experimental Model Score Comparison"
                )

                fig.update_layout(
                    yaxis_title="Model Score (%)",
                    xaxis_title="IPL Teams",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Show all team scores

                with st.expander(
                    "View All Historical Team Scores"
                ):

                    all_scores = scores.sort_values(
                        "Model Score",
                        ascending=False
                    )

                    st.dataframe(
                        all_scores,
                        use_container_width=True
                    )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

            st.warning(
                "Check whether the selected teams and "
                "venue exist in the model training encoders."
            )


# =====================================================
# 7. TEAM ANALYSIS
# =====================================================

elif page == "Team Analysis":

    st.header("🏆 Team Performance Analysis")

    teams = sorted(
        set(matches["team1"].dropna())
        | set(matches["team2"].dropna())
    )

    selected_team = st.selectbox(
        "Select Team",
        teams
    )

    team_matches = matches[
        (matches["team1"] == selected_team)
        | (matches["team2"] == selected_team)
    ]

    wins = team_matches[
        team_matches["winner"] == selected_team
    ].shape[0]

    total = team_matches["match_id"].nunique()

    win_rate = (
        wins / total * 100
        if total else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Matches Played",
        total
    )

    c2.metric(
        "Matches Won",
        wins
    )

    c3.metric(
        "Win Rate",
        f"{win_rate:.2f}%"
    )

    season_wins = (
        team_matches[
            team_matches["winner"] == selected_team
        ]
        .groupby("season_year")["match_id"]
        .nunique()
        .reset_index(name="Wins")
    )

    fig = px.bar(
        season_wins,
        x="season_year",
        y="Wins",
        title=f"{selected_team} - Season-wise Wins"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# 8. PLAYER ANALYSIS
# =====================================================

elif page == "Player Analysis":

    st.header("⭐ Player Performance Analysis")

    batter_stats = (
        deliveries.groupby("striker")
        .agg(
            Runs=("runs_off_bat", "sum"),
            Fours=(
                "runs_off_bat",
                lambda x: (x == 4).sum()
            ),
            Sixes=(
                "runs_off_bat",
                lambda x: (x == 6).sum()
            )
        )
        .reset_index()
        .rename(
            columns={"striker": "Player"}
        )
        .sort_values(
            "Runs",
            ascending=False
        )
    )

    st.subheader("Top 10 Run Scorers")

    top_batters = batter_stats.head(10)

    fig = px.bar(
        top_batters,
        x="Runs",
        y="Player",
        orientation="h",
        color="Runs",
        title="Top 10 IPL Batters"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Top 10 Wicket Takers")

    dismissed = deliveries.dropna(
        subset=["player_dismissed"]
    )

    bowler_wickets = (
        dismissed[
            ~dismissed["wicket_type"].isin([
                "run out",
                "retired hurt",
                "obstructing the field"
            ])
        ]
        .groupby("bowler")
        .size()
        .reset_index(name="Wickets")
        .sort_values(
            "Wickets",
            ascending=False
        )
        .head(10)
    )

    fig = px.bar(
        bowler_wickets,
        x="Wickets",
        y="bowler",
        orientation="h",
        color="Wickets",
        title="Top 10 Bowlers"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Batter Statistics")

    st.dataframe(
        batter_stats.head(20),
        use_container_width=True
    )


# =====================================================
# 9. SEASON RECORDS
# =====================================================

elif page == "Season Records":

    st.header("📊 IPL Season Records")

    # -------------------------------------------------
    # 1. SEASON-WISE TEAM WINS
    # -------------------------------------------------

    st.subheader("🏆 Season-wise Team Wins")

    season_team_wins = (
        matches.dropna(subset=["winner", "season_year"])
        .groupby(["season_year", "winner"])["match_id"]
        .nunique()
        .reset_index(name="Wins")
    )

    fig = px.density_heatmap(
        season_team_wins,
        x="season_year",
        y="winner",
        z="Wins",
        title="IPL Team Wins Across Seasons",
        color_continuous_scale="Viridis"
    )

    fig.update_layout(
        xaxis_title="IPL Season",
        yaxis_title="Team",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # 2. ORANGE CAP - TOP RUN SCORER EACH SEASON
    # -------------------------------------------------

    st.subheader("🧢 Orange Cap - Season-wise Top Run Scorers")

    orange_cap = (
        deliveries.dropna(subset=["season", "striker"])
        .groupby(["season", "striker"])["runs_off_bat"]
        .sum()
        .reset_index(name="Runs")
    )

    # Keep the highest run scorer(s) in each season.
    # If two players are tied, both are displayed.
    orange_cap_max = orange_cap.groupby("season")["Runs"].transform("max")
    orange_cap = orange_cap[orange_cap["Runs"] == orange_cap_max].copy()

    orange_cap["season_year"] = pd.to_numeric(
        orange_cap["season"].astype(str).str.extract(r"(\d{4})")[0],
        errors="coerce"
    )

    orange_cap = (
        orange_cap.sort_values(["season_year", "Runs"], ascending=[True, False])
        .rename(columns={"striker": "Player", "season": "Season"})
        .reset_index(drop=True)
    )

    st.markdown("### 🏅 Orange Cap Winners")

    st.dataframe(
        orange_cap[["Season", "Player", "Runs"]],
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 📈 Orange Cap - Runs Comparison")

    orange_fig = px.bar(
        orange_cap,
        x="Season",
        y="Runs",
        color="Runs",
        text="Runs",
        hover_data=["Player"],
        title="Highest Run Scorer in Each IPL Season",
        color_continuous_scale="Oranges"
    )

    orange_fig.update_traces(textposition="outside")
    orange_fig.update_layout(
        xaxis_title="IPL Season",
        yaxis_title="Total Runs",
        height=500,
        showlegend=False
    )

    st.plotly_chart(orange_fig, use_container_width=True)

    # -------------------------------------------------
    # 3. PURPLE CAP - TOP WICKET TAKER EACH SEASON
    # -------------------------------------------------

    st.divider()
    st.subheader("🟣 Purple Cap - Season-wise Top Wicket Takers")

    bowler_deliveries = deliveries.dropna(
        subset=["season", "bowler", "player_dismissed"]
    ).copy()

    # Exclude dismissals that are not credited to the bowler.
    non_bowler_dismissals = [
        "run out",
        "retired hurt",
        "obstructing the field",
        "retired out"
    ]

    bowler_deliveries["wicket_type_clean"] = (
        bowler_deliveries["wicket_type"].astype(str).str.strip().str.lower()
    )

    bowler_deliveries = bowler_deliveries[
        ~bowler_deliveries["wicket_type_clean"].isin(non_bowler_dismissals)
    ]

    purple_cap = (
        bowler_deliveries.groupby(["season", "bowler"])
        .size()
        .reset_index(name="Wickets")
    )

    if not purple_cap.empty:
        purple_cap_max = purple_cap.groupby("season")["Wickets"].transform("max")
        purple_cap = purple_cap[purple_cap["Wickets"] == purple_cap_max].copy()

        purple_cap["season_year"] = pd.to_numeric(
            purple_cap["season"].astype(str).str.extract(r"(\d{4})")[0],
            errors="coerce"
        )

        purple_cap = (
            purple_cap.sort_values(["season_year", "Wickets"], ascending=[True, False])
            .rename(columns={"bowler": "Player", "season": "Season"})
            .reset_index(drop=True)
        )

        st.markdown("### 🏅 Purple Cap Winners")
        st.dataframe(
            purple_cap[["Season", "Player", "Wickets"]],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 📊 Purple Cap - Wickets Comparison")
        purple_fig = px.bar(
            purple_cap,
            x="Season",
            y="Wickets",
            color="Wickets",
            text="Wickets",
            hover_data=["Player"],
            title="Highest Wicket Taker in Each IPL Season",
            color_continuous_scale="Purples"
        )

        purple_fig.update_traces(textposition="outside")
        purple_fig.update_layout(
            xaxis_title="IPL Season",
            yaxis_title="Wickets",
            height=500,
            showlegend=False
        )
        st.plotly_chart(purple_fig, use_container_width=True)
    else:
        st.info("No wicket records are available for Purple Cap analysis.")

    # -------------------------------------------------
    # 4. OVERALL TOP RUN SCORER IN THE DATASET
    # -------------------------------------------------

    st.divider()
    st.subheader("⭐ Highest Run Scorer Across All Seasons")

    overall_top_scorer = (
        deliveries.dropna(subset=["striker"])
        .groupby("striker")["runs_off_bat"]
        .sum()
        .reset_index(name="Total Runs")
        .sort_values("Total Runs", ascending=False)
    )

    if not overall_top_scorer.empty:
        top_player = overall_top_scorer.iloc[0]["striker"]
        top_runs = int(overall_top_scorer.iloc[0]["Total Runs"])

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Top Run Scorer", top_player)
        metric_col2.metric("Career Runs in Dataset", f"{top_runs:,}")

    st.caption(
        "Note: Orange Cap and Purple Cap leaders are calculated from the "
        "available ball-by-ball dataset. These are data-derived leaders, "
        "not independently verified official award records. Purple Cap "
        "counts exclude run outs, retired hurt, obstructing the field, "
        "and retired out dismissals."
    )


# =====================================================
# 10. DATA EXPLORER
# =====================================================

elif page == "Data Explorer":

    st.header("📁 IPL Dataset Explorer")

    dataset_choice = st.radio(
        "Choose Dataset",
        ["Matches", "Deliveries"],
        horizontal=True
    )

    if dataset_choice == "Matches":

        selected_data = matches

    else:

        selected_data = deliveries

    st.write(
        "Dataset Shape:",
        selected_data.shape
    )

    st.dataframe(
        selected_data.head(100),
        use_container_width=True
    )

    csv = selected_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Dataset CSV",
        data=csv,
        file_name=f"ipl_{dataset_choice.lower()}.csv",
        mime="text/csv"
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.caption(
    "IPL Cricket Analytics & Prediction | "
    "Data Science Project"
)
