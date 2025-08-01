import os

def ensure_dir(path: str) -> None:
   """
   Create the directory if it doesn't exist.
   """
   os.makedirs(path, exist_ok=True)