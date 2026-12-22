import argparse
import copy
import csv
import importlib
import json
import random
import time
from hashlib import sha256

import numpy as np
import torch

p = importlib.import_module("06_securitas_pilot")
BATCH = 256


def export_csv(path, rows):
    tmp = path.with_suffix(".tmp")

    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "val_pct",
            "overhead_pct",
            "original_bytes",
            "extra_bytes",
            "seconds",
            "peak_mib"
        ])

        writer.writerows(rows)

    tmp.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=[42, 43, 44]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        required=True
    )

    args = parser.parse_args()
    seed = args.seed

    if args.epochs < 1 or not torch.cuda.is_available():
        raise RuntimeError("Positive epoch count and CUDA required")

    # Reproducibility
    p.set_seed(seed)

    # Input files
    source = p.INPUTS / "train_val_only.pkl"
    weights = p.INPUTS / f"appnet_seed{seed}.pth"

    # Verify input consistency when resuming
    signature = [
        seed,
        BATCH,
        sha256(source.read_bytes()).hexdigest(),
        sha256(weights.read_bytes()).hexdigest()
    ]

    # Load training and validation data
    with source.open("rb") as f:
        data = p.DataReader(f).load()

    train = p.make_loader(data, "train", BATCH, True)

    # The test key contains validation data only
    val = p.make_loader(data, "test", BATCH, False)

    del data

    if (len(train.dataset), len(val.dataset)) != (1890, 270):
        raise ValueError("Check script 05 inputs")

    # Load and freeze APP-Net
    model = p.APPNet()

    model.load_state_dict(
        torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        )
    )

    model.cuda().eval().requires_grad_(False)

    # Verify initial validation accuracy
    with torch.no_grad():
        before, _ = p.test_epoch(model, val)

    if round(270 * before) != {42: 199, 43: 192, 44: 201}[seed]:
        raise ValueError("APP-Net validation mismatch")

    print(f"Seed {seed} | Validation before: {100 * before:.2f}%")

    # Initialize the original Securitas agent
    actor = p.MeteredAgent(
        model,
        train,
        val,
        204,
        [0.6, 0.2, 0.2],
        0.7
    )

    actor.build_robot(
        rl_batch=BATCH,
        lr=0.001
    )

    actor.mind.cuda()

    actor.optimizer = torch.optim.Adam(
        actor.mind.parameters(),
        lr=0.001
    )

    # Output directory
    folder = p.ROOT / "checkpoints" / f"securitas_seed{seed}"

    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "last.pt"
    log = folder / "history.csv"

    rows, best, best_epoch = [], None, 0

    # Resume previous training
    if path.exists():

        saved = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        meta = json.loads(saved["metadata"])

        if meta["signature"] != signature:
            raise ValueError("Input files changed. Resume cancelled.")

        actor.mind.load_state_dict(saved["policy"])

        actor.optimizer.load_state_dict({
            "state": saved["adam"],
            "param_groups": meta["groups"]
        })

        rows = meta["rows"]
        best = saved["best"]
        best_epoch = meta["best_epoch"]

        # Restore random number generators
        version, keys, gaussian = meta["python_rng"]

        random.setstate((version, tuple(keys), gaussian))

        np.random.set_state(tuple(meta["numpy_rng"]))

        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])

        del saved

        export_csv(log, rows)

        print(f"Restored epoch {len(rows)}")

    # Training loop
    for epoch in range(len(rows) + 1, args.epochs + 1):

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        # Train one epoch
        actor.reinforcement_learn(
            steps=1,
            f=None
        )

        # Reset bandwidth counters
        actor.original = actor.extra = 0

        # Validation
        with torch.no_grad():
            acc, _ = actor.test_acc(model, val)

        torch.cuda.synchronize()

        seconds = time.perf_counter() - start

        peak = torch.cuda.max_memory_allocated() / 2**20

        pct = 100 * round(acc * 270) / 270

        overhead = 100 * actor.extra / actor.original

        rows.append([
            epoch,
            pct,
            overhead,
            actor.original,
            actor.extra,
            seconds,
            peak
        ])

        # Select the best policy using validation accuracy
        if best is None or pct < rows[best_epoch - 1][1]:

            best = copy.deepcopy(actor.mind.state_dict())

            best_epoch = epoch

        # Save optimizer and random generator states
        opt = actor.optimizer.state_dict()

        rng = list(np.random.get_state())
        rng[1] = rng[1].tolist()

        meta = dict(
            signature=signature,
            rows=rows,
            best_epoch=best_epoch,
            groups=opt["param_groups"],
            python_rng=random.getstate(),
            numpy_rng=rng
        )

        state = dict(
            policy=actor.mind.state_dict(),
            best=best,
            adam=opt["state"],
            metadata=json.dumps(meta),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state()
        )

        # Save checkpoint safely
        tmp = path.with_suffix(".tmp")

        with tmp.open("wb") as f:
            torch.save(state, f)

        tmp.replace(path)

        # Export measurements
        export_csv(log, rows)

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"| Val {pct:.2f}% "
            f"| Overhead {overhead:.2f}% "
            f"| {seconds:.1f}s "
            f"| {peak:.0f} MiB "
            f"| Best epoch {best_epoch}",
            flush=True
        )

    print("Completed epochs:", len(rows))
    print("Saved to:", folder)


if __name__ == "__main__":
    main()