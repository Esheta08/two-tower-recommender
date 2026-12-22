"""Download MovieLens-1M (about 6 MB) from GroupLens into data/ml-1m/."""
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    DATA.mkdir(exist_ok=True)
    zip_path = DATA / "ml-1m.zip"
    if not zip_path.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for name in ("ml-1m/ratings.dat", "ml-1m/users.dat", "ml-1m/movies.dat"):
            z.extract(name, DATA)
    print(f"Extracted to {DATA / 'ml-1m'}")


if __name__ == "__main__":
    main()
