import pandas as pd
import json
import re
import nltk
from pathlib import Path
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords

# 🧭 Dynamic project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 📁 NLTK data path (relative to repo or overrideable)
NLTK_PATH = PROJECT_ROOT / "nltk_data"
if str(NLTK_PATH) not in nltk.data.path:
   nltk.data.path.append(str(NLTK_PATH))

# 🧠 Initialize tokenizer and stopwords
stop_words = set(stopwords.words("english"))
tokenizer = TreebankWordTokenizer()

# 📄 Load and clean news data from JSON
def load_and_clean_news(json_path: Path) -> pd.DataFrame:
   with open(json_path, "r") as f:
      raw_news = json.load(f)

   df = pd.DataFrame(raw_news)
   df["timestamp"] = pd.to_datetime(df["publishedAt"])
   df["cleaned_text"] = df["text"].apply(clean_text)
   return df

# 🧽 Text cleaning using safe word tokenizer
def clean_text(text: str) -> str:
   text = re.sub(r"http\S+|[^a-zA-Z\s]", "", text)
   words = tokenizer.tokenize(text.lower())
   filtered = [w for w in words if w not in stop_words and len(w) > 2]
   return " ".join(filtered)

# 🕒 Floor timestamps to uniform intervals
def align_on_interval(df: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
   df = df.copy()
   df["timestamp"] = df["timestamp"].dt.floor(freq)
   return df

# 📈 Create return-based labels for price movements
def construct_labels(price_df: pd.DataFrame, interval: str = "1h", pct_threshold: float = 0.003, time_column: str = "Datetime") -> pd.DataFrame:
   df = price_df.copy().sort_values(time_column)
   df[time_column] = pd.to_datetime(df[time_column], utc=True).dt.floor(interval)
   df = df.set_index(time_column).resample(interval).last()
   df["return"] = df["Close"].pct_change(fill_method=None).fillna(0)
   df["label"] = (df["return"] > pct_threshold).astype(int)
   return df.reset_index()[[time_column, "label"]].rename(columns={time_column: "timestamp"})