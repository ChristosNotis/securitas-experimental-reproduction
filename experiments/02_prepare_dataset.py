import csv
import pickle
import random

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path


# Project paths
ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "Securitas"
    / "web_attack_models"
    / "data"
    / "iscx_session.pkl"
)

# Verified SHA-256 of the original dataset
EXPECTED = (
    "0691e72f695e259d0273cd6fe59061001"
    "baf0a82635e1d2baf7baee195e56e2f"
)

# Experimental configuration
SPLITS = ("train", "validation", "test")
SEED = 42


# Extract the packet sizes used by APP-Net
def app_input(session):

    sizes = [
        size
        for _, size, direction in session
        if size and direction
    ][:512]

    if len(sizes) < 15 or max(sizes) > 1518:
        raise ValueError("Unexpected session")

    return tuple(sizes)


def main():

    # Verify the original dataset
    raw = SOURCE.read_bytes()

    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError(
            "Unexpected dataset. Check the Securitas commit."
        )

    data = pickle.loads(raw)

    labels = sorted(data["train"])

    groups = defaultdict(list)

    remaining = {}

    # Combine the original training and testing sessions
    for label in labels:

        sessions = (
            data["train"][label]
            + data["test"][label]
        )

        n = len(sessions)

        # Calculate per-class split sizes
        val = round(n * 0.1)
        test = round(n * 0.2)

        remaining[label] = [
            n - val - test,
            val,
            test
        ]

        # Group identical APP-Net inputs together
        for session in sessions:

            groups[app_input(session)].append(
                (label, session)
            )

    # Reproducible random generator
    rng = random.Random(SEED)

    batches = list(groups.values())

    rng.shuffle(batches)

    # Allocate larger groups first
    batches.sort(key=len, reverse=True)

    output = {
        split: {
            label: []
            for label in labels
        }
        for split in SPLITS
    }

    # Assign complete groups to a single split
    for batch in batches:

        counts = Counter(
            label for label, _ in batch
        )

        options = [
            i for i in range(3)
            if all(
                remaining[k][i] >= count
                for k, count in counts.items()
            )
        ]

        if not options:
            raise ValueError(
                "Cannot fit group into split quotas"
            )

        weights = [
            min(remaining[k][i] for k in counts)
            for i in options
        ]

        i = rng.choices(
            options,
            weights=weights,
            k=1
        )[0]

        for label, session in batch:

            output[SPLITS[i]][label].append(
                session
            )

            remaining[label][i] -= 1

    # Calculate final distribution
    rows = [
        [
            k,
            *(len(output[s][k]) for s in SPLITS)
        ]
        for k in labels
    ]

    totals = [
        sum(row[i] for row in rows)
        for i in (1, 2, 3)
    ]

    # Verify the expected split sizes
    if (
        totals != [1890, 270, 540]
        or any(map(any, remaining.values()))
    ):
        raise ValueError(
            "Unexpected split sizes"
        )

    # Verify that no identical APP-Net inputs
    # appear in different splits
    seen = set()

    for split in SPLITS:

        keys = {
            app_input(x)
            for k in labels
            for x in output[split][k]
        }

        if seen & keys:
            raise ValueError(
                "Overlapping APP-Net inputs"
            )

        seen.update(keys)

    # Create output directories
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    # Save the prepared dataset
    with (ROOT / "data/iscx_split.pkl").open("wb") as f:

        pickle.dump(
            output,
            f,
            protocol=4
        )

    # Export distribution statistics
    with (ROOT / "results/02_split_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["category", *SPLITS])

        writer.writerows(rows)

        writer.writerow(["TOTAL", *totals])

    # Display results
    print("=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print("Seed:", SEED)

    print(
        "Train / validation / test:",
        *totals
    )

    print(
        "Unique APP-Net inputs:",
        len(seen)
    )

    print("Shared inputs across splits: 0")

    print("\nDataset saved to data/iscx_split.pkl")

    print(
        "Summary saved to results/02_split_summary.csv"
    )


if __name__ == "__main__":
    main()