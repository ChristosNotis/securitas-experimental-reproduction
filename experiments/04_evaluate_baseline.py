import csv
import pickle
import sys

from pathlib import Path
from statistics import mean, stdev

import torch


# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Import original APP-Net implementation
sys.path.insert(
    0,
    str(ROOT / "Securitas" / "web_attack_models")
)

from model import APPNet
from train_app_net import make_loader


# Experimental configuration
SEEDS = (42, 43, 44)


# Restrict dataset loading
class DataReader(pickle.Unpickler):

    def find_class(self, module, name):

        raise pickle.UnpicklingError(name)

# Compatibility with PyTorch 1.13.1
class CheckpointPickle:

    class Unpickler(pickle.Unpickler):

        def find_class(self, module, name):

            allowed = {
                ("collections", "OrderedDict"),
                ("torch._utils", "_rebuild_tensor_v2"),
            }

            if (module, name) not in allowed:
                raise pickle.UnpicklingError(
                    f"Unexpected: {module}.{name}"
                )

            return super().find_class(module, name)


# Locate the three trained models
def find_models():

    models = {}

    for path in sorted(
        (ROOT / "checkpoints").glob(
            "appnet_*/APP_net.pth"
        )
    ):

        history_path = path.with_name("history.csv")

        with history_path.open(newline="") as f:

            history = list(csv.DictReader(f))

        # Ignore incomplete and trial runs
        if [int(r["epoch"]) for r in history] != list(
            range(1, 51)
        ):
            continue

        # Load our locally trained checkpoint
        state = torch.load(
            path,
            map_location="cpu",
            pickle_module=CheckpointPickle,
            weights_only=False
        )

        config = state["config"]

        seed = config["seed"]

        # Verify experimental parameters
        if (
            seed not in SEEDS
            or config["batch_size"] != 128
            or config["epochs"] != 50
        ):
            continue

        # Identify the best validation epoch
        best = max(
            history,
            key=lambda r: float(r["val_pct"])
        )

        # Verify checkpoint consistency
        if (
            state["epoch"] != int(best["epoch"])
            or abs(
                state["val_pct"]
                - float(best["val_pct"])
            ) > 1e-6
        ):

            raise ValueError(
                f"Checkpoint mismatch: {path}"
            )

        # Prevent duplicate runs
        if seed in models:

            raise ValueError(
                f"Multiple runs for seed {seed}"
            )

        models[seed] = state

    # Verify that all required models exist
    if set(models) != set(SEEDS):

        raise ValueError(
            f"Missing seeds: {set(SEEDS) - set(models)}"
        )

    return models


# Disable gradient calculations during evaluation
@torch.no_grad()
def main():

    print("=" * 60)
    print("APP-NET BASELINE EVALUATION")
    print("=" * 60)

    # Locate trained checkpoints
    models = find_models()

    # Load the prepared dataset
    with (ROOT / "data/iscx_split.pkl").open("rb") as f:

        data = DataReader(f).load()

    # Load only the independent test set
    test, _ = make_loader(
        data,
        "test",
        128,
        False
    )

    del data

    n = len(test.dataset)

    # Verify test set size
    if n != 540:

        raise ValueError(
            f"Expected 540 test sessions, found {n}"
        )

    # Select computing device
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Test samples:", n)
    print("Models found:", len(models))

    # Initialize the original architecture
    model = APPNet().to(device).eval()

    rows = []

    # Evaluate each trained model
    for seed in SEEDS:

        state = models[seed]

        model.load_state_dict(
            state["model"]
        )

        correct = 0

        for x, y in test:

            # Generate predictions
            pred = model(
                x.to(device)
            ).argmax(dim=1).cpu()

            # Count correct predictions
            correct += (pred == y).sum().item()

        # Calculate test accuracy
        acc = 100 * correct / n

        rows.append([
            seed,
            state["epoch"],
            state["val_pct"],
            correct,
            n,
            acc
        ])

        print(
            f"Seed {seed} | "
            f"Epoch {state['epoch']} | "
            f"{correct}/{n} | "
            f"Test Accuracy: {acc:.2f}%"
        )

    # Calculate statistical measures
    scores = [row[-1] for row in rows]

    print("\n" + "=" * 60)
    print("BASELINE RESULTS")
    print("=" * 60)

    print(
        f"Mean test accuracy: {mean(scores):.2f}%"
    )

    print(
        f"Sample SD: {stdev(scores):.2f} pp"
    )

    print("Paper accuracy: 78.80%")

    print(
        f"Difference from paper: "
        f"{mean(scores) - 78.80:+.2f} pp"
    )

    # Export experimental results
    out = ROOT / "results/04_baseline.csv"

    out.parent.mkdir(exist_ok=True)

    with out.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "seed",
            "epoch",
            "val_pct",
            "correct",
            "total",
            "test_pct"
        ])

        writer.writerows(rows)

    print("\nSaved:", out)


if __name__ == "__main__":
    main()