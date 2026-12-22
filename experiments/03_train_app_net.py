import argparse
import csv
import pickle
import sys
import time

from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm


# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Import the original implementation
sys.path.insert(
    0,
    str(ROOT / "Securitas" / "web_attack_models")
)

from model import APPNet
from train_app_net import make_loader


# Restrict dataset loading to simple data structures
class DataReader(pickle.Unpickler):

    def find_class(self, module, name):

        raise pickle.UnpicklingError(
            f"Unexpected object: {module}.{name}"
        )


# Execute one training or validation epoch
def run_epoch(model, loader, device, optimizer=None):

    training = optimizer is not None

    model.train(training)

    loss_sum = 0
    correct = 0
    count = 0

    with torch.set_grad_enabled(training):

        for x, y in tqdm(
            loader,
            desc="Train" if training else "Validation"
        ):

            # Transfer data to GPU or CPU
            x = x.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad()

            # Forward propagation
            logits = model(x)

            # Calculate Cross Entropy Loss
            loss = torch.nn.functional.cross_entropy(
                logits,
                y
            )

            if training:

                # Backpropagation
                loss.backward()

                # Update network weights
                optimizer.step()

            # Calculate performance metrics
            count += y.numel()

            loss_sum += loss.item() * y.numel()

            correct += (
                logits.argmax(1) == y
            ).sum().item()

    average_loss = loss_sum / count

    accuracy = 100 * correct / count

    return average_loss, accuracy


def main():

    # Command-line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:

        parser.error(
            "Epochs and batch size must be positive"
        )

    # Reproducibility settings
    torch.manual_seed(args.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # Select computing device
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("APP-NET TRAINING")
    print("=" * 60)

    print(
        "Device:",
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU"
    )

    print("PyTorch version:", torch.__version__)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Random seed:", args.seed)
    print("Learning rate:", 0.001)

    # Load our prepared dataset
    with (ROOT / "data/iscx_split.pkl").open("rb") as f:

        data = DataReader(f).load()

    # Create training loader
    train, _ = make_loader(
        data,
        "train",
        args.batch_size,
        True
    )

    # Create validation loader
    val, _ = make_loader(
        data,
        "validation",
        args.batch_size,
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
            "Check the output of 02_prepare_dataset.py"
        )

    # Initialize the original APP-Net architecture
    model = APPNet().to(device)

    # Initialize Adam optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Create a separate directory for each run
    run = datetime.now().strftime(
        "appnet_%Y%m%d_%H%M%S"
    )

    out = ROOT / "checkpoints" / run

    out.mkdir(parents=True)

    best = -1

    # Create training history file
    with (out / "history.csv").open(
        "w",
        newline=""
    ) as f:

        log = csv.writer(f)

        log.writerow([
            "epoch",
            "train_loss",
            "train_pct",
            "val_loss",
            "val_pct",
            "seconds"
        ])

        # Main training loop
        for epoch in range(1, args.epochs + 1):

            start = time.perf_counter()

            # Training phase
            tl, ta = run_epoch(
                model,
                train,
                device,
                optimizer
            )

            # Validation phase
            vl, va = run_epoch(
                model,
                val,
                device
            )

            seconds = time.perf_counter() - start

            # Save epoch statistics
            log.writerow([
                epoch,
                tl,
                ta,
                vl,
                va,
                seconds
            ])

            f.flush()

            print(
                f"Epoch {epoch}: "
                f"train {ta:.2f}% | "
                f"val {va:.2f}% | "
                f"{seconds:.1f}s"
            )

            # Save the best validation checkpoint
            if va > best:

                best = va

                state = {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_pct": best,
                    "config": vars(args)
                }

                with (out / "APP_net.pth").open("wb") as target:

                    torch.save(state, target)

    # Display GPU memory consumption
    if device.type == "cuda":

        print(
            f"Peak GPU allocated: "
            f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
        )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best validation accuracy: {best:.2f}%")

    print("Saved to:", out)


if __name__ == "__main__":
    main()