import os
import sys
import pandas as pd
import yfinance as yf

RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"
KAGGLE_FILE = "raw_analyst_ratings.csv"
NEWS_FILE = "raw_partner_headlines.csv"
PRICE_FILE = "AAPL_prices.csv"
MACRO_FILE = "GMD.csv"
TICKER_META_FILE = "ticker_metadata.csv"

def ensure_dirs():
   os.makedirs(RAW_PATH, exist_ok=True)
   os.makedirs(PROCESSED_PATH, exist_ok=True)
   print(f"[✓] Verified directories: {RAW_PATH}/ and {PROCESSED_PATH}/")

def check_kaggle_file():
   kaggle_path = os.path.join(RAW_PATH, KAGGLE_FILE)
   if os.path.exists(kaggle_path):
      print(f"[✓] Kaggle file found: {KAGGLE_FILE}")
   else:
      print(f"[⚠️] Missing Kaggle file: {KAGGLE_FILE}")
      print("    → Please download it from:")
      print("      https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests")
      print("    → Then move it into:", RAW_PATH)
      
def check_macro_file():
   macro_path = os.path.join(RAW_PATH, MACRO_FILE)
   if os.path.exists(macro_path):
      print(f"[✓] Macro indicators file found: {MACRO_FILE}")
   else:
      print(f"[⚠️] Missing macro indicators file: {MACRO_FILE}")
      print("    → Download it from the Global Macro Database:")
      print("      https://www.globalmacrodata.com/")
      print("    → Then move it into:", RAW_PATH)

def check_ticker_metadata():
   meta_path = os.path.join(RAW_PATH, TICKER_META_FILE)
   if os.path.exists(meta_path):
      print(f"[✓] Ticker metadata file found: {TICKER_META_FILE}")
   else:
      print(f"[⚠️] Missing ticker metadata file: {TICKER_META_FILE}")
      print("    → Download it from GitHub:")
      print("      https://gist.github.com/pbatoon0316/638ed5749ab669fe381e4307ce22767d")
      print("    → Then move it into:", RAW_PATH)
        
def download_price_data():
   price_path = os.path.join(RAW_PATH, PRICE_FILE)
   if os.path.exists(price_path):
      print(f"[✓] AAPL price data already exists: {PRICE_FILE}")
      return

   print("[⏳] Attempting to download AAPL hourly price data...")
   try:
      aapl = yf.Ticker("AAPL")
      df = aapl.history(period="730d", interval="1h")
      if df.empty:
         print("[⚠️] Hourly data not available. Falling back to daily prices...")
         df = aapl.history(period="10y", interval="1d")
      df.reset_index().to_csv(price_path, index=False)
      print(f"[✓] Price data saved: {PRICE_FILE}")
   except Exception as e:
      print("[❌] Failed to download price data:", e)
      

def check_news_file():
   news_path = os.path.join(RAW_PATH, NEWS_FILE)
   if os.path.exists(news_path):
      print(f"[✓] News file found: {NEWS_FILE}")
   else:
      print(f"[⚠️] Missing news file: {NEWS_FILE}")
      print("    → Download it from the Kaggle dataset:")
      print("      https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests")
      print("    → Then move it into:", RAW_PATH)
   
        
def main():
   ensure_dirs()
   check_kaggle_file()
   check_news_file()
   check_macro_file()
   check_ticker_metadata()
   download_price_data()
   print("\n[✅] Data setup complete.")

if __name__ == "__main__":
   main()