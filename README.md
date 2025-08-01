# 📈 news_predict

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![NLTK](https://img.shields.io/badge/NLTK-v3.8.1-green)](https://www.nltk.org/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen)]()

A modular pipeline for forecasting market movements using financial news sentiment, analyst ratings, and price action features.

---

## 📁 Project Overview

This repository processes raw financial news, price data, and analyst ratings into a structured feature matrix for predictive modeling. It includes reusable scripts and notebooks to clean text, extract sentiment, label returns, and engineer features — all aligned to your `data_manifest.json`.

---

## 📂 Directory Structure
```text
news_predict/
├── data/
├── raw/
│   └── processed/
├── notebooks/
├── src/
├── models/
├── setup_project.py        # Initializes environment & data folders 
├── data_setup.py           # Helper utilities for setup 
├── data_validator.py       # Validates file formats vs. manifest 
├── requirements.txt        # Dependencies 
└── README.md               
```
---

## 🚀 Pipeline Summary (`main.ipynb`)

The modeling pipeline runs sequentially through these stages:

### 🔹 News Cleaning
Text is stripped of URLs, punctuation, stopwords, and tokenized using NLTK's `TreebankWordTokenizer`.

### 🔹 Sentiment Scoring
VADER assigns sentiment scores (`compound`, `pos`, `neg`, `neu`) to each headline. Results are saved to `sentiment_scores.csv`.

### 🔹 Price Labeling
Price data is bucketed by time and labeled based on a threshold for percent change (e.g. 0.3%).

### 🔹 Feature Engineering
Aggregates sentiment, price volatility, and momentum signals per interval, and merges them with labels.

---

## 🛠 setup_project.py
This script bootstraps the project environment and prepares resources:

- Creates folder structure (`data/raw`, `data/processed`, etc.)
- Downloads NLTK resources:
  - `punkt` tokenizer
  - English `stopwords`
  - `vader_lexicon` for sentiment
- Validates all files against `data_manifest.json`
- Optionally generates sentiment scores via `generate_sentiment_scores()`

Run it with:

```bash
# Clone the repo
git clone https://github.com/brweinstein/news_predict.git
cd news_predict

# (Optional) Create a Python 3.10 virtual environment
python3.10 -m venv venv310
source venv310/bin/activate

# Install dependencies
pip install -r requirements.txt
```



### 📦 Dependencies
Listed in requirements.txt:
pandas
nltk
swifter

These handle data loading, natural language processing, and fast sentiment scoring with parallelization.

### 📜 License
This project uses the MIT License.
Feel free to fork, adapt, and extend for financial prediction or research applications.

### 💬 Notes
- Built for reproducibility in WSL2 and Linux-native environments.
- All artifacts follow the data_manifest.json schema.
- Modular code structure supports CLI tools, notebooks, and script-based execution.