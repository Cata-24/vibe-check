# Vibe Check

Workplace sentiment analysis using Natural Language Processing and temporal context.

## Academic Context

This project was developed in an academic environment at the Faculty of Engineering of the University of Porto (FEUP) for the Artificial Intelligence (Inteligência Artificial - IA) course. Developed in a team of 3 students: Vasco Gonçalves, Catarina Bastos, and Martim Neves.

## Overview

Vibe Check is a machine learning system designed to monitor workplace communication sentiment. Rather than relying on infrequent and lagging employee satisfaction surveys, the system classifies messages from workspace platforms (such as Slack or email threads) into three categories: Positive, Neutral, or Negative.

In addition to text content, the model incorporates temporal metadata (the hour the message was sent). Evaluating communication time alongside lexical patterns allows the classifier to account for contextual shifts, such as stress indicators in late-night communications versus standard business hours.

## Features

- Multi-Class Sentiment Classification: Predicts whether a message conveys Positive, Neutral, or Negative sentiment.
- Temporal Context Integration: Combines message text with time-of-day information to improve classification accuracy.
- Interactive Web Interface: Streamlit-based UI for testing individual messages with custom timestamps.
- Class Probability Breakdown: Visualizes confidence scores across all sentiment classes via interactive bar charts.
- Algorithm Comparison Suite: Evaluation script comparing multiple classifiers under single-feature (text only) and multi-feature (text + timestamp) configurations.
- Deep Learning Variant: Alternative model utilizing a Multilayer Perceptron (MLP) neural network paired with TF-IDF representations.

## Technologies Used

- Python: Core programming language.
- Scikit-Learn: End-to-end machine learning pipeline, including:
  - Feature extraction: `CountVectorizer` (Bag-of-Words) and `TfidfVectorizer` (Term Frequency-Inverse Document Frequency).
  - Categorical encoding: `OneHotEncoder` for timestamp feature representation.
  - Composition: `ColumnTransformer` and `Pipeline` for reproducible data preprocessing and model chaining.
  - Classifiers: `MultinomialNB` (Multinomial Naive Bayes), `DecisionTreeClassifier`, `RandomForestClassifier`, and `MLPClassifier` (Multilayer Perceptron).
  - Evaluation: `accuracy_score` and `classification_report` (precision, recall, F1-score).
- Pandas: Dataset loading, feature extraction, and input structuring for inference.
- Streamlit: Interactive web dashboard for real-time model interaction and probability charting.

## Methodology and Model Comparison

The preprocessing pipeline processes heterogeneous inputs simultaneously:
1. Message text is vectorized into token frequencies.
2. The transmission hour (0–23) is transformed using one-hot encoding.
3. Both feature sets are merged into a unified sparse feature matrix.

An empirical benchmark was conducted on a synthetic workspace dataset using a 75/25 train-test split with fixed random seeds for reproducibility:

| Model | Text + Hour Accuracy | Text Only Accuracy |
| --- | --- | --- |
| Multinomial Naive Bayes | 83% | 79% |
| Random Forest | 69% | 68% |
| Decision Tree | 57% | 57% |

Incorporating temporal context consistently improved classification accuracy across models, with Multinomial Naive Bayes achieving the strongest performance at 83% accuracy.

## Project Structure

```text
.
├── app.py              # Primary Streamlit application (Multinomial Naive Bayes)
├── deep_learning.py    # Secondary Streamlit application (MLP Neural Network + TF-IDF)
├── compare_models.py   # Benchmark script evaluating models and feature combinations
├── dataset.csv         # Labeled dataset containing messages, timestamps, and sentiments
├── requirements.txt    # Project dependencies
└── P2-VibeCheck.pdf    # Project presentation and technical documentation
```

## Getting Started

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### 1. Clone the Repository

```bash
git clone https://github.com/ceraizi/ia-proj2.git
cd ia-proj2
```

### 2. Set Up a Virtual Environment

On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

### Main Web Application (Naive Bayes)

To launch the primary web interface:

```bash
streamlit run app.py
```

Once running, navigate to `http://localhost:8501` in your browser. Enter any message, select the time sent, and click "Vibe Check" to view the predicted sentiment and probability distribution.

### Deep Learning Edition (MLP)

To run the Multilayer Perceptron variation:

```bash
streamlit run deep_learning.py
```

### Model Comparison Benchmark

To run the offline evaluation and compare model metrics in the terminal:

```bash
python compare_models.py
```

## Authors

Developed by:
- Catarina Bastos (up202307631)
- Martim Neves (up202305501)
- Vasco Gonçalves (up202305513)

Faculty of Engineering of the University of Porto (FEUP)
Artificial Intelligence (Inteligência Artificial - IA)
