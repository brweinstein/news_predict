import os
import json
import pandas as pd

MANIFEST_PATH = "data_manifest.json"

def validate_file(path, expected_cols):
   if not os.path.exists(path):
      print(f"[❌] Missing file: {path}")
      return False
   try:
      df = pd.read_csv(path, nrows=1)
      missing_cols = [col for col in expected_cols if col not in df.columns]
      if missing_cols:
         print(f"[⚠️] {path} missing columns: {missing_cols}")
         return False
      print(f"[✓] {path} structure looks good.")
      return True
   except Exception as e:
      print(f"[❌] Failed to read {path}: {e}")
      return False

def main():
   with open(MANIFEST_PATH, "r") as f:
      manifest = json.load(f)

   for folder, files in manifest.items():
      for filename, columns in files.items():
         path = os.path.join(folder, filename)
         validate_file(path, columns)

if __name__ == "__main__":
   main()