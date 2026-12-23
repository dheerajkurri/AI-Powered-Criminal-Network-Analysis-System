# AI-Powered Criminal Network Analysis System

An interactive dashboard that turns records of people and their contacts into a network, then uses graph analytics and machine learning to help an investigator understand it.

It finds key people and groups, suggests hidden links, scores risk, watches new contacts live and simulates how arrests would break up the network.

> **The included data is synthetic.** All names and records are randomly generated and do not refer to real people.

## Contents

- [Features](#features)
- [Results](#results)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Live monitoring](#live-monitoring)
- [Using your own data](#using-your-own-data)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future work](#future-work)
- [Author](#author)

## Features

The dashboard has 10 tabs:

| Tab | What it shows |
|---|---|
| Overview | Network size, activity over time and risk levels |
| Live Monitor | New contacts as they arrive, with alerts |
| Network | Interactive map of people and links |
| Key Players | Most important people, ranked by a combined score |
| Communities | Detected groups, their size and most influential member |
| Hidden Links | Pairs of people who are probably connected |
| Risk & Anomalies | Risk scores and unusual behaviour, with reasons |
| Suspect Profile | One person's contacts, scores and connection path to another person |
| Disruption | Effect of arresting people in different orders |
| Model Evaluation | Accuracy compared with the known answers |

You can filter by interaction type, date and link strength, choose the grouping algorithm, and download reports as CSV files.

## Results

Measured on the sample data: 137 people, 402 links and 6 gangs.

| Module | Metric | Result |
|---|---|---|
| Community detection (Louvain) | Modularity | 0.77 |
| Community detection | NMI / ARI against the true gangs | 1.00 / 1.00 |
| Hidden link prediction (Random Forest) | ROC-AUC | **0.89** |
| Hidden link prediction | Precision / recall | 0.76 / 0.79 |
| Best simple method for comparison (Jaccard) | ROC-AUC | 0.74 |
| Role classifier (Random Forest) | Accuracy / macro F1 | 0.96 / 0.91 |

Community detection is perfect here because the synthetic gangs have strong internal links. Real data would be less clear.

To get these numbers yourself, run `python tests/smoke_test.py`. They can change slightly with other library versions.

## How it works

```
CSV files or sample data
          |
   Check and filter
          |
   Build the network        people = nodes, contacts = weighted links
          |
   +------+--------+-------------+--------------+
   |               |             |              |
Key players     Groups      Hidden links   Risk and anomalies
   |               |             |              |
   +------+--------+-------------+--------------+
          |
   Dashboard, live alerts and arrest simulation
```

### 1. Building the network

All contacts between the same two people become one link:

```
link weight = sum of (number of contacts x type weight)
```

| Contact type | Weight |
|---|:---:|
| Financial transaction | 3.0 |
| Meeting | 2.5 |
| Arrested together | 2.0 |
| Phone call | 1.0 |
| Social media | 0.5 |

### 2. Key players

The score from 0 to 100 combines five network measures:

| Measure | Share | What it finds |
|---|:---:|---|
| PageRank | 30% | Overall influence |
| Betweenness | 25% | Brokers between groups |
| Eigenvector | 20% | Contacts of other important people |
| Strength | 15% | Many strong contacts |
| Closeness | 10% | People who can reach others quickly |

Each person also gets a position: Core, Broker, Inner circle, Member or Peripheral.

### 3. Groups

Louvain is the default algorithm. Greedy modularity and label propagation are also available.

### 4. Hidden links

1. Hide 20% of the known links.
2. Describe each pair with nine features, such as common contacts, distance, same group and same city.
3. Train a Random Forest with 300 trees to separate real links from unconnected pairs.
4. Test it on 30% of the pairs, which it has not seen.
5. Score unconnected pairs up to three steps apart and list the most likely ones.

### 5. Risk and anomalies

| Part of the risk score | Share |
|---|:---:|
| Influence (PageRank) | 30% |
| Prior arrests | 25% |
| Position between groups (betweenness) | 20% |
| Financial links | 15% |
| Links to other groups | 10% |

The result is Low, Medium, High or Critical. An Isolation Forest also marks the most unusual 5% of people and explains why in plain words.

### 6. Arrest simulation

People are removed one by one, using five orders: key player score, betweenness, number of contacts, risk score and random. After each removal, the app measures the largest remaining group, the number of groups and how easily information can still travel.

## Tech stack

| Part | Technology |
|---|---|
| Language | Python |
| Dashboard | Streamlit |
| Network analysis | NetworkX |
| Machine learning | scikit-learn |
| Data | pandas, NumPy |
| Charts and network map | Plotly, PyVis |

## Project structure

```
criminal-network-analysis/
  app.py                       Streamlit dashboard
  run.bat                      Starts the app on Windows
  requirements.txt             Python packages
  data/
    generate_sample_data.py    Creates the synthetic data
    persons.csv                People
    interactions.csv           Contacts between people
    ground_truth.csv           True gang and role, for evaluation only
    live_interactions.csv      Contacts read by the live monitor
  src/
    graph_builder.py           Checks data and builds the network
    analysis.py                Network measures and key players
    communities.py             Group detection
    link_prediction.py         Hidden link prediction
    risk.py                    Risk score, anomalies and role classifier
    disruption.py              Arrest simulation
    live.py                    Live feeds and alerts
    visualize.py               Interactive network map
    pipeline.py                Runs all steps in order
  tools/
    push_events.py             Writes test events for the live monitor
  tests/
    smoke_test.py              Runs every module and prints its accuracy
```

## Setup

You need Python 3.12 or newer and Git. The commands are for Windows PowerShell.

```powershell
git clone https://github.com/dheerajkurri/AI-Powered-Criminal-Network-Analysis-System.git
cd AI-Powered-Criminal-Network-Analysis-System\criminal-network-analysis
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The sample data loads automatically.

On Windows you can also double-click `run.bat`. It installs the packages and starts the app.

To check that everything works:

```powershell
python tests/smoke_test.py
```

The last line should be `ALL CHECKS PASSED`.

## Live monitoring

1. Open the **Live Monitor** tab.
2. Choose **Simulated feed** and press **Start**.

New contacts arrive every few seconds, and the key player and risk scores are updated.

| Alert | When it appears |
|---|---|
| Unknown person | Someone not in the records contacts a known person |
| Prediction confirmed | A hidden link suggested by the model appears |
| Cross-group contact | Two people from different groups make first contact |
| Large money transfer | 15 or more transactions in one event |
| Rising key player | Someone enters the top 10 |

To read events from a file, choose **Watch CSV file** and run this in a second terminal, in the same folder and with the virtual environment active:

```powershell
python tools/push_events.py
```

This starts `data/live_interactions.csv` again from empty and adds new events every second.

## Using your own data

Choose **Upload CSV files** in the sidebar.

| File | Required columns | Optional columns |
|---|---|---|
| `persons.csv` | `person_id`, `name` | `age`, `gender`, `city`, `prior_arrests` |
| `interactions.csv` | `source`, `target`, `interaction_type` | `date` (YYYY-MM-DD), `count` |
| `ground_truth.csv` (optional) | `person_id`, `true_gang`, `true_role` | |

Hidden link prediction needs at least 30 links.

## Limitations and responsible use

- This is a student project for learning and demonstration, not a tool for real decisions about people.
- A high score means a person is central in the data. **It is not evidence of a crime.** A human must check every result.
- Prior arrests are part of the risk score, so any bias in past policing would affect it.
- Results come from synthetic data, and accuracy on real data has not been tested.
- Leaders who speak only through others can rank below their lieutenants.
- The app has no login or access control. Do not use it with real personal data.

## Future work

- Graph neural networks for link and role prediction
- Extracting people and contacts from case report text
- Map view of locations
- Graph database, such as Neo4j, for larger networks
- User login, roles and an audit log

## Author

**K.Dheeraj**
B.Tech Computer Science and Engineering (Cyber Security)
