from pathlib import Path
from .sample_data import generate_sample

if __name__ == "__main__":
    print(generate_sample(Path(__file__).parents[2] / "data" / "sample_canteen.csv"))
