import csv
import importlib
import json

from hashlib import sha256
from statistics import mean, stdev

import torch


# Reuse the original Securitas implementation
p = importlib.import_module("06_securitas_pilot")


# Experimental configuration
BEST = {
    42: 216,
    43: 338,
    44: 119
}

REPEATS = range(1001, 1006)

BATCH = 256


# Evaluate one trained Securitas policy
@torch.no_grad()
def evaluate(seed, test, reference):

    # Locate the trained checkpoint
    path = (
        p.ROOT
        / "checkpoints"
        / f"securitas_seed{seed}"
        / "last.pt"
    )

    saved = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    meta = json.loads(saved["metadata"])

    epoch = meta["best_epoch"]

    weights = p.INPUTS / f"appnet_seed{seed}.pth"

    history = meta["rows"]

    # Verify checkpoint consistency
    if (
        meta["signature"][:2] != [seed, BATCH]
        or meta["signature"][3]
        != sha256(weights.read_bytes()).hexdigest()
        or [r[0] for r in history]
        != list(range(1, 501))
        or epoch != BEST[seed]
        or epoch != min(
            history,
            key=lambda r: r[1]
        )[0]
    ):

        raise ValueError(
            f"Checkpoint mismatch for seed {seed}"
        )

    # Reproducibility
    p.set_seed(seed)

    # Load the corresponding APP-Net model
    model = p.APPNet()

    model.load_state_dict(
        torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        )
    )

    model.cuda().eval()

    n = len(test.dataset)

    correct = 0

    original = 0

    # Evaluate APP-Net without Securitas
    for x, y, _ in test:

        pred = model(
            x.cuda()
        ).argmax(1).cpu()

        correct += (
            pred == y.view(-1)
        ).sum().item()

        original += x.sum().item()

    # Verify the previously measured baseline
    if (correct, n) != (
        int(reference["correct"]),
        int(reference["total"])
    ):

        raise ValueError(
            f"Baseline mismatch for seed {seed}: "
            f"{correct}/{n}"
        )

    # Initialize the original Securitas agent
    actor = p.MeteredAgent(
        model,
        None,
        test,
        204,
        [0.6, 0.2, 0.2],
        0.7
    )

    actor.build_robot(
        rl_batch=BATCH,
        lr=0.001
    )

    # Load the best validation checkpoint
    actor.mind.load_state_dict(
        saved["best"]
    )

    actor.mind.cuda().eval()

    del saved

    print(
        f"Seed {seed} | "
        f"Epoch {epoch} | "
        f"Baseline {correct}/{n}",
        flush=True
    )

    rows = []

    # Repeat evaluation with fixed random seeds
    for trial in REPEATS:

        p.set_seed(trial)

        actor.original = 0
        actor.extra = 0

        # Evaluate APP-Net with Securitas
        acc, _ = actor.test_acc(
            model,
            test
        )

        # Verify bandwidth measurements
        if (
            actor.original != original
            or original <= 0
        ):

            raise ValueError(
                "Byte count mismatch"
            )

        hits = round(acc * n)

        # Store experimental measurements
        rows.append(
            dict(
                seed=seed,
                epoch=epoch,
                eval_seed=trial,
                total=n,
                correct_before=correct,
                correct_after=hits,
                before_pct=100 * correct / n,
                after_pct=100 * hits / n,
                reduction_pp=100 * (correct - hits) / n,
                original_bytes=original,
                extra_bytes=actor.extra,
                overhead_pct=100 * actor.extra / original
            )
        )

        print(
            f"  {trial} | "
            f"After {100 * hits / n:.2f}% | "
            f"Overhead {rows[-1]['overhead_pct']:.2f}%",
            flush=True
        )

    return rows


def main():

    # Verify GPU availability
    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA required"
        )

    # Load the original independent test set
    with (
        p.ROOT / "data/iscx_split.pkl"
    ).open("rb") as f:

        data = p.DataReader(f).load()

    test = p.make_loader(
        data,
        "test",
        BATCH,
        False
    )

    del data

    # Verify test dataset size
    if len(test.dataset) != 540:

        raise ValueError(
            "Expected 540 test sessions"
        )

    folder = p.ROOT / "results"

    # Load reference baseline measurements
    with (
        folder / "04_baseline.csv"
    ).open(
        encoding="utf-8-sig"
    ) as f:

        baseline = {
            int(r["seed"]): r
            for r in csv.DictReader(f)
        }

    rows = []

    # Evaluate all three trained policies
    for seed in BEST:

        rows.extend(
            evaluate(
                seed,
                test,
                baseline[seed]
            )
        )

    # Export all 15 evaluation runs
    out = folder / "08_securitas_test.csv"

    with out.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)

    # Calculate statistical results
    print(
        "\nTEST RESULTS | "
        "Mean and sample SD across 3 training seeds"
    )

    for key in (
        "before_pct",
        "after_pct",
        "reduction_pp",
        "overhead_pct"
    ):

        # Average repetitions within each training seed
        scores = [
            mean(
                r[key]
                for r in rows
                if r["seed"] == s
            )
            for s in BEST
        ]

        print(
            f"{key}: {mean(scores):.2f} | "
            f"SD {stdev(scores):.2f} pp"
        )

    print("Saved:", out)


if __name__ == "__main__":
    main()