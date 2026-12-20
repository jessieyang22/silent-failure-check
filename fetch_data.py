"""Download the four public tau-bench trajectory files (MIT license, Sierra) and verify SHA256."""
import hashlib
import pathlib
import urllib.request

COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"
BASE = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{COMMIT}/historical_trajectories/"
FILES = {
    "gpt-4o-airline.json": "e9e6c0297660c537f83d4fd9c476ce7a9a86ecd2784874b7bfc13be598e37bfa",
    "gpt-4o-retail.json": "df01707894836168ff0ec9616b0bf08f66c7e5afcf313e5fe4f7a2f5c2ec938b",
    "sonnet-35-new-airline.json": "fe62fcd514b855b36f156dd4c3c7748597b392b006aff739b53337a9f3ba94d1",
    "sonnet-35-new-retail.json": "0df526398e9d2720c32d340815cffb04fe8c4f8a61b1f4f84bf3bb558f760131",
}
RAW = pathlib.Path(__file__).parent / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        path = RAW / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"hash mismatch for {name}: {got}")
        print("ok", name)


if __name__ == "__main__":
    main()
