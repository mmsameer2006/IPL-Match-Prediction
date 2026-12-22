# 🏏 IPL Match Prediction & Cricket Analytics

<p align="center">
  <b>An End-to-End Data Science and Machine Learning Project</b>
</p>

<p align="center">
  Analyzing IPL cricket history, discovering team and player performance trends, and exploring machine learning-based match outcome predictions.
</p>

---

## 📌 Project Overview

The IPL Match Prediction & Cricket Analytics project focuses on analyzing historical Indian Premier League (IPL) cricket data using Data Science and Machine Learning techniques.

This project explores match results, team performance, player statistics, batting and bowling trends, seasonal records, and match outcomes.

It also develops machine learning models to experiment with predicting match winners based on historical match information.

An interactive Streamlit dashboard is developed to make cricket statistics and prediction results easier to explore.

## 🎯 Project Objectives

- Analyze historical IPL match and ball-by-ball delivery data.
- Identify the most successful IPL teams.
- Analyze top-performing batsmen and bowlers.
- Explore Orange Cap and Purple Cap records.
- Study batting, bowling, and scoring patterns.
- Analyze Super Overs and high-scoring innings.
- Compare team performances across seasons.
- Develop machine learning models for match winner prediction.
- Build an interactive cricket analytics dashboard.

## 📂 Dataset Description

This project uses two datasets:

### 1. Matches Dataset

Contains historical IPL match-level information.

Important columns:

- `match_id`
- `season`
- `date`
- `venue`
- `team1`
- `team2`
- `toss_winner`
- `toss_decision`
- `winner`
- `player_of_match`
- `winner_runs`
- `winner_wickets`
- `umpire1`
- `umpire2`

### 2. Deliveries Dataset

Contains ball-by-ball information for IPL matches.

Important columns:

- `match_id`
- `season`
- `innings`
- `ball`
- `batting_team`
- `bowling_team`
- `striker`
- `bowler`
- `runs_off_bat`
- `extras`
- `wicket_type`
- `player_dismissed`

### Dataset Statistics

| Dataset | Approximate Records |
|---|---:|
| Matches | 1,243 |
| Deliveries | 295,732 |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Scikit-learn | Machine Learning |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data analysis |
| Git & GitHub | Version control |

## 🧹 Data Preprocessing

The following preprocessing operations were performed:

- Inspected dataset structure and data types.
- Identified missing values.
- Checked and handled duplicate records.
- Converted columns into appropriate data types.
- Standardized and prepared team and player information.
- Processed season information.
- Created additional features for analysis.
- Calculated total runs using batting runs and extras.
- Prepared cleaned datasets for exploratory analysis and modeling.

Cleaned datasets are stored in the `Cleaned_Dataset` directory.

## 📊 Exploratory Data Analysis

The project includes several cricket analytics investigations.

### Team Performance Analysis

- Total matches won by each team.
- Team performance across seasons.
- Team win comparisons.
- Batting-first and chasing performance.

### Player Performance Analysis

- Highest run scorers.
- Top wicket takers.
- Player boundary statistics.
- Individual batting performances.
- Bowling economy and wicket statistics.

### Match Analysis

- Toss decision analysis.
- Venue-wise match analysis.
- Player of the Match trends.
- Super Over analysis.
- High-scoring innings analysis.
- Umpire appearance analysis.

### Seasonal Analysis

- Season-wise match trends.
- Team performance heatmaps.
- Orange Cap leaders.
- Purple Cap leaders.

## 📈 Data Visualizations

The following visualizations are generated from the IPL datasets.

### 1. Team Wins Analysis

<img src="reports/visualizations/team_wins.png" width="100%" alt="IPL Team Wins Analysis">

### 2. Top Batters Analysis

<img src="reports/visualizations/top_batters.png" width="100%" alt="Top IPL Batters">

### 3. Top Bowlers Analysis

<img src="reports/visualizations/top_bowlers.png" width="100%" alt="Top IPL Bowlers">

### 4. Orange Cap Analysis

<img src="reports/visualizations/orange_cap.png" width="100%" alt="Orange Cap Leaders">

### 5. Purple Cap Analysis

<img src="reports/visualizations/purple_cap.png" width="100%" alt="Purple Cap Leaders">

### 6. IPL Match Prediction Scores

<img src="reports/visualizations/all_teams_prediction_score.png" width="100%" alt="IPL Prediction Scores">

## 🤖 Machine Learning

Machine learning techniques are used to explore historical IPL match outcomes.

### Models Implemented

1. Random Forest Classifier
2. Decision Tree Classifier
3. Logistic Regression

### Features Used

- Season Year
- Team 1
- Team 2
- Venue
- Toss Winner
- Toss Decision

### Target Variable

`winner`

### Model Evaluation

The following accuracy results were obtained during the recorded evaluation:

| Machine Learning Model | Accuracy |
|---|---:|
| Random Forest | 50.82% |
| Decision Tree | 38.52% |
| Logistic Regression | 14.34% |

**Random Forest** achieved the highest accuracy among these three models.

The Random Forest model also achieved approximately 47.79% average accuracy in the recorded 5-fold cross-validation evaluation.

These results indicate that match winner prediction remains a challenging task. The models are experimental and their scores should not be treated as guaranteed match outcomes.

## 🔮 Match Prediction

The project includes a machine learning-based prediction workflow.

Users can provide:

- Season year
- Team 1
- Team 2
- Venue
- Toss winner
- Toss decision

The trained model generates a prediction and displays its model scores.

**Important:** The current model is a multiclass historical-team classifier. Its output scores are not calibrated real-world probabilities, and the predicted class may not be one of the two selected teams. This is an experimental baseline rather than a validated two-team winner prediction system.

## 🖥️ Streamlit Dashboard

An interactive Streamlit dashboard is included to explore IPL statistics.

### Dashboard Features

- IPL overview and key statistics.
- Match prediction interface.
- Team performance analysis.
- Player batting and bowling statistics.
- Season-wise team records.
- Orange Cap analysis.
- Dataset exploration.
- CSV dataset download.

### Run the Dashboard

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
IPL Match Prediction/
│
├── Dataset/
│   ├── matches.csv
│   └── deliveries.csv
│
├── Cleaned_Dataset/
│   ├── matches_cleaned.csv
│   ├── deliveries_cleaned.csv
│   └── matches_prediction.csv
│
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA_Analysis.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   ├── 05_Advanced_Cricket_Analysis.ipynb
│   └── 06_Match_Prediction.ipynb
│
├── models/
│   ├── ipl_random_forest.pkl
│   ├── feature_encoders.pkl
│   └── target_encoder.pkl
│
├── reports/
│   └── visualizations/
│       ├── team_wins.png
│       ├── top_batters.png
│       ├── top_bowlers.png
│       ├── orange_cap.png
│       ├── purple_cap.png
│       └── all_teams_prediction_score.png
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd "IPL Match Prediction"
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💡 Key Insights

The analysis helps explore:

- Differences in team performance across IPL seasons.
- Historical batting and bowling performance.
- Seasonal run-scoring and wicket-taking leaders.
- Match outcomes based on toss decisions and venues.
- Frequency of high-scoring innings.
- Historical Super Over occurrences.
- Differences between chasing and batting-first outcomes.

These findings are descriptive observations from the available historical dataset, not guarantees of future performance.

## 🚀 Future Improvements

- Improve prediction performance using chronological validation.
- Build a dedicated two-team winner prediction model.
- Introduce player-form and team-form features.
- Add venue-specific performance features.
- Improve model calibration and evaluation.
- Add live IPL score integration.
- Enhance dashboard interactivity.
- Deploy the application publicly.

## 🏁 Conclusion

The IPL Match Prediction & Cricket Analytics project demonstrates an end-to-end Data Science workflow, including data cleaning, exploratory data analysis, feature engineering, machine learning, model evaluation, and interactive dashboard development.

It provides an opportunity to understand cricket data through statistical analysis and experiment with machine learning-based match outcome prediction.

---

<p align="center">
  <b>🏏 IPL Match Prediction & Cricket Analytics</b>
  <br>
  Built with Python, Data Science and Machine Learning.
</p>

## 👨‍💻 Author

**Mohamed Sameer M**

Data Science & AI Enthusiast

- GitHub: [@mmsameer2006](https://github.com/mmsameer2006)
- LinkedIn: [Connect with me](https://linkedin.com/in/mohamed-sameer-m-13893636b/)

---

<p align="center">
  Developed with ❤️ by Mohamed Sameer M
</p>