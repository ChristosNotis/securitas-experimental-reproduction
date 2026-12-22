import pickle
import sys
import time

from pathlib import Path

import torch


# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Import original Securitas implementation
sys.path.insert(
    0,
    str(ROOT / "Securitas" / "web_securitas_training")
)

from train_securitas import (
    APPNet,
    agent,
    make_loader,
    set_seed,
    test_epoch
)


# Experimental configuration
INPUTS = ROOT / "checkpoints" / "securitas_inputs"

BATCH = 128


# Restrict dataset loading
class DataReader(pickle.Unpickler):

    def find_class(self, module, name):

        raise pickle.UnpicklingError(name)


# Extend the original agent with bandwidth measurements
class MeteredAgent(agent):

    def apply_patch(self, combo, clip_batch, direction):

        result = super().apply_patch(
            combo,
            clip_batch,
            direction
        )

        # Record bandwidth only during validation
        if not self.mind.training:

            self.original += int(result[1])
            self.extra += int(result[2])

        return result


def main():

    print("=" * 60)
    print("SECURITAS PILOT EXPERIMENT")
    print("=" * 60)

    # Verify CUDA availability
    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is required")

    # Reproducibility
    set_seed(42)

    print("Device:", torch.cuda.get_device_name(0))
    print("Seed: 42")
    print("Batch size:", BATCH)
    print("Epochs: 1")

    # Load training and validation data
    with (
        INPUTS / "train_val_only.pkl"
    ).open("rb") as f:

        data = DataReader(f).load()

    # Create training loader
    train = make_loader(
        data,
        "train",
        BATCH,
        True
    )

    # The test key contains validation data
    val = make_loader(
        data,
        "test",
        BATCH,
        False
    )

    del data

    # Verify dataset sizes
    sizes = (
        len(train.dataset),
        len(val.dataset)
    )

    print("Training samples:", sizes[0])
    print("Validation samples:", sizes[1])

    if sizes != (1890, 270):

        raise ValueError(
            "Check the output of script 05"
        )

    # Load our previously trained APP-Net
    weights = torch.load(
        INPUTS / "appnet_seed42.pth",
        map_location="cpu",
        weights_only=True
    )

    model = APPNet()

    model.load_state_dict(weights)

    # Freeze APP-Net weights
    model.cuda().eval().requires_grad_(False)

    # Measure initial validation accuracy
    with torch.no_grad():

        before, _ = test_epoch(
            model,
            val
        )

    print(
        f"Validation before: {100 * before:.2f}%"
    )

    # Verify the original validation result
    if round(before * 270) != 199:

        raise ValueError(
            "Expected 199/270 for seed 42. Check inputs."
        )

    # Initialize the original Securitas agent
    actor = MeteredAgent(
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

    # Move policy network to GPU
    actor.mind.cuda()

    # Initialize optimizer after GPU transfer
    actor.optimizer = torch.optim.Adam(
        actor.mind.parameters(),
        lr=0.001
    )

    # Preserve initial weights for verification
    initial = [
        p.detach().clone()
        for p in actor.mind.parameters()
    ]

    print(
        "\nRunning 1 pilot epoch...",
        flush=True
    )

    # Start performance measurements
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    # Execute one training epoch
    actor.reinforcement_learn(
        steps=1,
        f=None
    )

    torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    # Verify that training updated the policy
    if not any(
        not torch.equal(p, q)
        for p, q in zip(
            initial,
            actor.mind.parameters()
        )
    ):

        raise RuntimeError(
            "Policy weights did not change"
        )

    # Initialize bandwidth counters
    actor.original = 0
    actor.extra = 0

    # Evaluate on validation data
    with torch.no_grad():

        after, _ = actor.test_acc(
            model,
            val
        )

    torch.cuda.synchronize()

    # Display pilot results
    print("\n" + "=" * 60)
    print("SECURITAS PILOT RESULTS")
    print("=" * 60)

    print(
        f"Validation before: {100 * before:.2f}%"
    )

    print(
        f"Validation after: {100 * after:.2f}%"
    )

    print(
        f"Accuracy reduction: "
        f"{100 * (before - after):.2f} pp"
    )

    print(
        f"Validation overhead: "
        f"{100 * actor.extra / actor.original:.2f}%"
    )

    print(
        f"Training time: {seconds:.1f} s"
    )

    print(
        f"Train + validation: "
        f"{time.perf_counter() - start:.1f} s"
    )

    print(
        f"Peak allocated: "
        f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
    )

    print("\nPILOT COMPLETED")


if __name__ == "__main__":
    main()