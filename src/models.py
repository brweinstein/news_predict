import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

class Trainer:
   def __init__(self):
      self.X: pd.DataFrame = pd.DataFrame()
      self.y: pd.Series = pd.Series(dtype="int")
      self.model = LogisticRegression(max_iter=1000)

   def load_data(self, path: str) -> "Trainer":
      df = pd.read_csv(path, parse_dates=["timestamp"])
      self.X = df.drop(columns=["timestamp", "label"])
      self.y = df["label"]
      return self

   def train_logistic(self) -> "Trainer":
      self.model.fit(self.X, self.y)
      return self

   def evaluate(self, X_test=None, y_test=None) -> None:
      if X_test is None or y_test is None:
         X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
      print(classification_report(y_test, self.model.predict(X_test)))

   def save(self, path: str) -> None:
      joblib.dump(self.model, path)