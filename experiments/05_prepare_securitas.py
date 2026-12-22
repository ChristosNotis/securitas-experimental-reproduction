import csv
import pickle
import runpy

from pathlib import Path

import torch


# Project paths
ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "checkpoints" / "securitas_inputs"


def main():

    print("=" * 60)
    print("SECURITAS INPUT PREPARATION")
    print("=" * 60)

    # Reuse the baseline checkpoint loader
    baseline = runpy.run_path(
        str(ROOT / "experiments/04_evaluate_baseline.py")
    )

    # Locate our three trained APP-Net models
    models = baseline["find_models"]()

    # Load baseline results
    with (
        ROOT / "results/04_baseline.csv"
    ).open(encoding="utf-8-sig") as f:

        rows = list(csv.DictReader(f))

    # Verify experimental seeds
    if sorted(
        int(r["seed"]) for r in rows
    ) != [42, 43, 44]:

        raise ValueError(
            "Unexpected baseline seeds"
        )

    # Load prepared ISCX dataset
    with (
        ROOT / "data/iscx_split.pkl"
    ).open("rb") as f:

        data = baseline["DataReader"](f).load()

    # Verify dataset sizes
    for split, expected in [
        ("train", 1890),
        ("validation", 270),
        ("test", 540)
    ]:

        n = sum(
            len(items)
            for items in data[split].values()
        )

        if n != expected:

            raise ValueError(
                f"{split}: expected {expected}, found {n}"
            )

    # Initialize original APP-Net architecture
    model = baseline["APPNet"]()

    # Verify checkpoint consistency
    for row in rows:

        seed = int(row["seed"])

        state = models[seed]

        if (
            state["epoch"] != int(row["epoch"])
            or abs(
                state["val_pct"]
                - float(row["val_pct"])
            ) > 1e-6
        ):

            raise ValueError(
                f"Baseline mismatch for seed {seed}"
            )

        # Verify compatibility of model weights
        model.load_state_dict(
            state["model"],
            strict=True
        )

    # Create output directory
    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # The original trainer uses the key "test"
    # for checkpoint selection.
    # We provide validation data under that key.
    train_val = {
        "train": data["train"],
        "test": data["validation"]
    }

    # Save training and validation data only
    with (
        OUT / "train_val_only.pkl"
    ).open("wb") as f:

        pickle.dump(
            train_val,
            f,
            protocol=4
        )

    # Export APP-Net weights for each seed
    for seed in sorted(models):

        state = models[seed]

        path = OUT / f"appnet_seed{seed}.pth"

        with path.open("wb") as f:

            torch.save(
                state["model"],
                f
            )

        print(
            f"Seed {seed} | "
            f"epoch {state['epoch']} | "
            f"{path.name}"
        )

    print("\n" + "=" * 60)
    print("PREPARATION COMPLETED")
    print("=" * 60)

    print("Training: 1890")
    print("Validation: 270")
    print("Held out: 540")

    print("\nSaved to:", OUT)


if __name__ == "__main__":
    main()