import os
import sys
import subprocess
import nltk

# 📍 Explicit NLTK data path
NLTK_PATH = os.path.expanduser("~/nltk_data")

# 📦 Install required Python packages
def install_packages():
   print("[⏳] Installing Python dependencies...")
   subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=True)
   subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

# 📚 Download essential NLTK datasets
def download_nltk_resources():
   print(f"[⏳] Downloading NLTK resources to {NLTK_PATH}...")
   nltk.download("punkt", download_dir=NLTK_PATH)
   nltk.download("stopwords", download_dir=NLTK_PATH)
   nltk.data.path.append(NLTK_PATH)
   print("[✅] NLTK resources ready.")

# ⚙️ Run project setup scripts
def run_pipeline_setup():
   print("[🚀] Running project data setup...")
   subprocess.run([sys.executable, "data_setup.py"], check=True)
   subprocess.run([sys.executable, "data_validator.py"], check=True)
   print("[✅] Data setup complete.")

def main():
   install_packages()
   download_nltk_resources()
   run_pipeline_setup()

if __name__ == "__main__":
   main()