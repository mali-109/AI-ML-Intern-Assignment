
import pickle
from pathlib import Path

files = [
    Path("models/best_message_classifier.pkl"),
    Path("AI_ML_Intern_Assignment/models/best_message_classifier.pkl")
]

for path in files:
    print("\nChecking:", path)
    print("Exists:", path.exists())

    if path.exists():
        print("Size:", path.stat().st_size, "bytes")

        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)

            print("LOAD SUCCESS")
            print("Type:", type(obj))

            if isinstance(obj, dict):
                print("Keys:", list(obj.keys()))

        except Exception as e:
            print("LOAD FAILED:", repr(e))
