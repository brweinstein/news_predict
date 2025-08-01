import pandas as pd

def load_kaggle_dataset(filepath: str, ticker: str = "AAPL") -> pd.DataFrame:
   """
   Load Kaggle news dataset and filter by ticker symbol.
   """
   df = pd.read_csv(filepath)

   if "headline" not in df.columns:
      raise ValueError("Expected column 'headline' not found in input file.")

   df = df[df["headline"].str.contains(ticker, case=False, na=False)].copy()
   df["timestamp"] = pd.to_datetime(df["date"])

   return df