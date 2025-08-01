import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas_ta as ta
from scipy.sparse import csr_matrix
import time
from pathlib import Path

# Initialize VADER once
VADER = SentimentIntensityAnalyzer()

def ensure_timestamp(df: pd.DataFrame) -> pd.DataFrame:
   """
   Guarantee a datetime 'timestamp' column exists.
   - If 'timestamp' exists, convert to datetime.
   - Elif 'date' exists, convert that to datetime 'timestamp'.
   - Else: error.
   Returns a new DataFrame (doesn't modify in place).
   """
   df = df.copy()
   # Support all possible timestamp columns in the manifest
   if "timestamp" in df.columns:
      df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
   elif "date" in df.columns:
      df["timestamp"] = pd.to_datetime(df["date"], utc=True)
   elif "Datetime" in df.columns:
      df["timestamp"] = pd.to_datetime(df["Datetime"], utc=True)
   else:
      raise ValueError("Missing 'timestamp', 'date', or 'Datetime' columns")
   return df

def kaggle_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
   PROJECT_ROOT = Path(__file__).resolve().parents[1]
   sentiment_path = PROJECT_ROOT / "data" / "processed" / "sentiment_scores.csv"

   sentiment_df = pd.read_csv(sentiment_path)
   merged = df.merge(
      sentiment_df[["headline", "compound"]],
      on="headline", how="left"
   )
   merged["sentiment_num"] = merged["compound"].fillna(0)

   merged = ensure_timestamp(merged)
   return merged[["timestamp", "sentiment_num"]]

def tfidf_features(df: pd.DataFrame, max_features: int = 500) -> pd.DataFrame:
   """Compute TF-IDF vectors over all cleaned news articles."""

   df = ensure_timestamp(df)
   # Use the correct column for cleaned text: 'cleaned_headline' as per your pipeline
   text_col = "cleaned_headline" if "cleaned_headline" in df.columns else ("cleaned_text" if "cleaned_text" in df.columns else None)
   if text_col is None:
       raise ValueError("No cleaned text column found. Expected 'cleaned_headline' or 'cleaned_text'.")
   texts = df[text_col].fillna("").astype(str)

   vec = TfidfVectorizer(max_features=max_features)
   matrix = csr_matrix(vec.fit_transform(texts)).toarray()

   tfidf_df = pd.DataFrame(
      matrix,
      columns=[f"tfidf_{w}" for w in vec.get_feature_names_out()]
   )
   tfidf_df["timestamp"] = df["timestamp"].values
   return tfidf_df

def technical_indicators(price_df: pd.DataFrame) -> pd.DataFrame:
   """Generate RSI, MACD, and Bollinger Bands using pandas-ta."""
   df = ensure_timestamp(price_df).set_index("timestamp")

   # Use 'Close' for technical indicators as per manifest
   if "Close" not in df.columns:
       raise ValueError("Expected 'Close' column in price data for technical indicators.")
   df.ta.rsi(length=14, append=True, close="Close")
   df.ta.macd(append=True, close="Close")
   df.ta.bbands(length=20, append=True, close="Close")

   df = df.reset_index()
   return df[["timestamp", "RSI_14", "MACD_12_26_9"]]

def build_feature_matrix(
   news_df: pd.DataFrame,
   price_df: pd.DataFrame,
   label_df: pd.DataFrame
) -> pd.DataFrame:
   """Merge sentiment, TF-IDF, technical indicators, and labels into one matrix."""
   
   # Print initial shapes for debugging
   print(f"Initial shapes - News: {news_df.shape}, Price: {price_df.shape}, Labels: {label_df.shape}")
   
   t0 = time.time()
   
   # 🔨 Ensure timestamps and remove duplicates early
   news_df = ensure_timestamp(news_df)
   price_df = ensure_timestamp(price_df).drop_duplicates(subset=["timestamp"])
   label_df = ensure_timestamp(label_df)
   
   # Align date ranges to reduce memory usage
   min_date = price_df["timestamp"].min()
   max_date = price_df["timestamp"].max()
   news_df = news_df[news_df["timestamp"].between(min_date, max_date)]
   label_df = label_df[label_df["timestamp"].between(min_date, max_date)]
   
   print(f"After date alignment - News: {news_df.shape}, Price: {price_df.shape}, Labels: {label_df.shape}")
   
   # 🧠 Sentiment features - compute on reduced dataset
   sent = kaggle_sentiment_features(news_df)
   sent_agg = (
      sent.groupby("timestamp")["sentiment_num"]
         .mean()
         .reset_index()
         .rename(columns={"sentiment_num": "sentiment"})
   )

   print(f"[⏱️] Sentiment aggregation took {time.time() - t0:.2f}s")
   
   t1 = time.time()
   
   # 📈 Technical indicators - compute only needed columns
   tech = technical_indicators(price_df[["timestamp", "Close"]])
   print(f"[⏱️] Technical indicators took {time.time() - t1:.2f}s")
   
   t2 = time.time()
   
   # 🧩 Optimize merge by using merge instead of join
   feat = (
      price_df[["timestamp"]]
      .merge(sent_agg, on="timestamp", how="left")
      .merge(tech, on="timestamp", how="left")
      .merge(label_df[["timestamp", "label"]], on="timestamp", how="left")
   )
   
   # 🏷️ Rename to match manifest
   feat = feat.rename(columns={
      "RSI_14": "volatility",
      "MACD_12_26_9": "momentum"
   })
   
   # Clean up with only needed columns
   feat = (
      feat[["timestamp", "sentiment", "volatility", "momentum", "label"]]
      .sort_values("timestamp")
      .ffill()
      .fillna(0)
   )

   print(f"[🧬] Merge + cleanup took {time.time() - t2:.2f}s")
   print(f"[✅] Total feature matrix time: {time.time() - t0:.2f}s")

   return feat