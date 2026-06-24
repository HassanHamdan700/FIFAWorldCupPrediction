# 🏆 FIFA World Cup 2026 Prediction App

Predicting the outcome of the **FIFA World Cup 2026** using Machine Learning and serving interactive simulations through a **Streamlit** dashboard. The models train on comprehensive historical datasets, latest FIFA rankings, squad market values, and team-level metrics from 1930 up to 2026.

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-app-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ml-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🌟 Key Features

- **🏆 Knockout Stage Predictions**: Simulates and predicts the 8 Quarter-finalists, 4 Semi-finalists, 2 Finalists, and the Ultimate World Cup Champion.
- **📅 Group Stage Simulations**: Re-creates predicted standings and match outcomes for the new 48-team tournament structure across all groups (A to L).
- **🔍 Interactive Team Explorer**: Inspect any country's probability of advancing through each phase (Quarter-finalist, Semi-finalist, Finalist, Winner) with dynamic Matplotlib visualization charts.
- **📊 Detailed Predictions Dashboard**: Compares machine learning raw probability scores and selected target predictions side-by-side.
- **📈 Advanced Metrics Visualizations**: Plots top teams by Quarter-finalist rating, cumulative winner scores, and stage-by-stage progression charts.
- **📋 Raw Data Viewer**: Browse the training dataset and final 2026 team/group rosters directly inside the dashboard.

---

## 📁 Project Structure

```text
FIFAWorldCup1930-2026Prediction/
│
├── dataset/
│   ├── archive (2)/
│   │   ├── train.csv                      # Historical team performance characteristics (1930-2022)
│   │   └── test.csv                       # 2026 participating teams and starting statistics
│   │
│   ├── archive (3)/
│   │   ├── wc_2026_fixtures.csv           # 2026 World Cup group fixtures
│   │   ├── wc_2026_teams.csv              # Teams and group rosters for 2026
│   │   ├── wc_all_editions.csv            # Historical World Cup edition statistics
│   │   ├── wc_all_matches.csv             # Match records from past iterations
│   │   └── wc_top_scorers.csv             # World Cup top scorers history
│   │
│   ├── archive (4)/
│   │   ├── fifa_ranking_2026-06-08.csv     # June 2026 FIFA rankings (pre-tournament snapshot)
│   │   ├── fifa_ranking_2022-10-06.csv     # 2022 FIFA rankings snapshot
│   │   ├── matches_1930_2022.csv          # Match results database (1930-2022)
│   │   ├── schedule_2026.csv              # Full tournament matches template
│   │   └── world_cup.csv                  # World Cup history metadata
│   │
│   └── fifa-world-cup-2026-prediction.ipynb # Model prototyping & Exploratory Data Analysis (Jupyter Notebook)
│
├── app.py                                 # Main Streamlit web application
├── run_app.bat                            # Executable shortcut for Windows systems
└── README.md                              # Project documentation (this file)
```

---

## 🤖 The Prediction Pipeline & ML Models

The application implements an end-to-end data preprocessing and machine learning pipeline:

1. **Random Forest Classifier**: Selected for predicting target outcomes of *Quarter-finalists* and the overall tournament *Winner*.
2. **Extra Trees Classifier**: Selected for predicting *Semi-finalists* and *Finalists*.

### 🧠 Feature Engineering Included:
- **Historical Pedigree**: World Cup titles, participations, and stage advancements (e.g., Round of 16, Quarter-finals, Finals).
- **Recent Performance Form**: Goal difference, win ratios, points per game, and overall momentum in the preceding 4 years.
- **Squad Market Value**: Aggregated market values (EUR) weighted relative to FIFA ranks and points.
- **Experience Index**: Computed as a combination of average squad age and total historic tournament participations.
- **Host Factor**: Accounting for the home crowd advantage (USA, Canada, and Mexico as co-hosts).

---

## 🚀 How to Set Up and Run

### 1. Installation of Prerequisites
Ensure you have Python 3.8 or higher installed on your system.

### 2. Install Dependencies
Install all required libraries via pip:
```bash
pip install streamlit pandas numpy matplotlib scikit-learn
```

### 3. Running the App
You can start the interactive Streamlit application in one of two ways:

* **Command Line Interface (CLI)**:
  Run this command in your project directory:
  ```bash
  streamlit run app.py
  ```

* **Windows Batch script**:
  Double-click on the `run_app.bat` file in the root folder to start the app automatically.

---

## 🛠️ Built With

- **Frontend Interface**: [Streamlit](https://streamlit.io/) - Fast dashboard layout.
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) - Predictive models, data encoders, and transformers.
- **Data Science**: [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) - Feature engineering, data scrubbing, and merging.
- **Charts & Plots**: [Matplotlib](https://matplotlib.org/) - Interactive probabilities and charts.
