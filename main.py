"""
/main.py
"""
from pathlib import Path

PROJECT_PATH: Path = Path(__file__).parent

MODEL_PATH: Path = PROJECT_PATH / "models" / "model.keras"

def main():
    print("Hello from fizz-buzz!")


if __name__ == "__main__":
    main()
