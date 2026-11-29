"""Send baseline and shifted RSI 14 batches to the three local LK-11 replicas."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "mlartifacts/1/models/m-73bb59608aa74fd9973bb39a64c4f070/artifacts/serving_input_example.json"


def get_addresses():
    return [
        subprocess.check_output(
            ["docker", "compose", "port", "--index", str(index), "model-api", "8080"],
            cwd=ROOT,
            text=True,
        ).strip()
        for index in range(1, 4)
    ]


def replay(name, sample, addresses, seconds):
    data = json.dumps(sample).encode("utf-8")
    deadline = monotonic() + seconds
    rounds = 0
    print(f"{name}: mulai pengiriman ke {len(addresses)} replika.", flush=True)
    while monotonic() < deadline:
        for address in addresses:
            request = Request(
                f"http://{address}/invocations",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=10) as response:
                json.load(response)
        rounds += 1
        sleep(1)
    print(f"{name}: {rounds} request berhasil pada setiap replika.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=45, help="Durasi per fase (detik).")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds harus lebih besar dari 0")

    with SAMPLE.open(encoding="utf-8") as sample_file:
        baseline = json.load(sample_file)
    shifted = deepcopy(baseline)
    frame = shifted["dataframe_split"]
    column = frame["columns"].index("RSI_14")
    for row in frame["data"]:
        row[column] = 90.0

    addresses = get_addresses()
    replay("Baseline (RSI asli)", baseline, addresses, args.seconds)
    replay("Simulasi shift (RSI 90)", shifted, addresses, args.seconds)


if __name__ == "__main__":
    main()
