import csv
import json
import pickle
from collections import Counter
from hashlib import sha256
from pathlib import Path


# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "01_dataset_summary.csv"


# Restrict loading to simple data structures
class DataReader(pickle.Unpickler):

    def find_class(self, module, name):
        raise pickle.UnpicklingError(
            f"Unexpected object: {module}.{name}"
        )


# Generate a fingerprint for each network session
def fingerprint(session):

    raw = json.dumps(
        session,
        separators=(",", ":"),
        allow_nan=False
    )

    return sha256(raw.encode("utf-8")).digest()


# Load and organize the dataset
def read_dataset(folder):

    path = (
        ROOT
        / "Securitas"
        / folder
        / "data"
        / "iscx_session.pkl"
    )

    with path.open("rb") as f:
        data = DataReader(f).load()

    if set(data) != {"train", "test"}:
        raise ValueError(f"Unexpected splits in {folder}")

    return {
        label: tuple(
            Counter(
                fingerprint(session)
                for session in data[split].get(label, [])
            )
            for split in ("train", "test")
        )
        for label in sorted(
            set(data["train"]) | set(data["test"])
        )
    }


def main():

    print("Inspecting ISCX datasets...\n")

    # Load both datasets
    app = read_dataset("web_attack_models")
    sec = read_dataset("web_securitas_training")

    rows = []

    # Compare sessions for each traffic category
    for label in sorted(set(app) | set(sec)):

        app_train, app_test = app.get(
            label, (Counter(), Counter())
        )

        sec_train, sec_test = sec.get(
            label, (Counter(), Counter())
        )

        # Verify that both datasets contain the same sessions
        if app_train + app_test != sec_train + sec_test:
            raise ValueError(
                f"Different session collections: {label}"
            )

        rows.append([
            label,

            app_train.total(),
            app_test.total(),

            sec_train.total(),
            sec_test.total(),

            (app_train & sec_train).total(),
            (app_train & sec_test).total(),

            (app_test & sec_train).total(),
            (app_test & sec_test).total()
        ])

    # Calculate totals
    totals = [
        sum(column)
        for column in list(zip(*rows))[1:]
    ]

    # CSV column names
    header = [
        "category",
        "app_train",
        "app_test",
        "sec_train",
        "sec_test",
        "app_train_sec_train",
        "app_train_sec_test",
        "app_test_sec_train",
        "app_test_sec_test"
    ]

    # Create results directory
    OUT.parent.mkdir(exist_ok=True)

    # Export results
    with OUT.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(header)
        writer.writerows(rows)
        writer.writerow(["TOTAL", *totals])

    # Display dataset statistics
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    for name, train, test in [
        ("APP-Net", *totals[:2]),
        ("Securitas", *totals[2:4])
    ]:

        total = train + test

        print(f"\n{name}")
        print(f"Total sessions: {total}")
        print(f"Training: {train} ({train / total:.2%})")
        print(f"Testing: {test} ({test / total:.2%})")

    # Display session overlaps
    print("\n" + "=" * 60)
    print("SESSION OVERLAP ANALYSIS")
    print("=" * 60)

    print(
        f"APP-Net train / Securitas train: {totals[4]}"
    )

    print(
        f"APP-Net train / Securitas test: {totals[5]}"
    )

    print(
        f"APP-Net test / Securitas train: {totals[6]}"
    )

    print(
        f"APP-Net test / Securitas test: {totals[7]}"
    )

    print("\nBoth datasets contain the same sessions.")

    print(f"\nResults saved to: {OUT}")


if __name__ == "__main__":
    main()