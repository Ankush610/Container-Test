import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler

import ray
from ray import train
from ray.train import ScalingConfig, RunConfig, CheckpointConfig
from ray.train.torch import TorchTrainer, TorchConfig
import ray.train.torch


class MnistModel(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 7 * 7, output_shape),
        )

    def forward(self, x: torch.Tensor):
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.classifier(x)
        return x


def train_one_epoch(model, train_loader, loss_fn, optimizer, epoch, device):
    start_time = time.time()

    model.train()
    total_loss = 0
    correct = 0
    total_samples = 0

    # DistributedSampler needs a fresh epoch seed each epoch for proper shuffling
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(epoch)

    for x_train, y_train in train_loader:
        # Note: Ray's prepare_data_loader already moves batches to the right
        # device automatically, but .to(device) here is a harmless no-op safeguard.
        x_train, y_train = x_train.to(device), y_train.to(device)

        y_pred = model(x_train)
        loss = loss_fn(y_pred, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predicted_labels = y_pred.argmax(dim=1)
        correct += (predicted_labels == y_train).sum().item()
        total_samples += y_train.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total_samples
    epoch_time = time.time() - start_time

    return {"train_loss": avg_loss, "train_acc": accuracy, "train_time": epoch_time}


def test_one_epoch(model, test_loader, loss_fn, epoch, device):
    start_time = time.time()

    model.eval()
    total_loss = 0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for x_test, y_test in test_loader:
            x_test, y_test = x_test.to(device), y_test.to(device)

            y_pred = model(x_test)
            loss = loss_fn(y_pred, y_test)
            total_loss += loss.item()

            predicted_labels = y_pred.argmax(dim=1)
            correct += (predicted_labels == y_test).sum().item()
            total_samples += y_test.size(0)

    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total_samples
    epoch_time = time.time() - start_time

    return {"test_loss": avg_loss, "test_acc": accuracy, "test_time": epoch_time}


def train_loop_per_worker(config: dict):
    """
    This function runs on every worker process (one per GPU).
    Ray Train handles process-group init, device placement, and
    wrapping the model in DDP for you.
    """
    epochs = config["epochs"]
    global_batch_size = config["batch_size"]
    lr = config["lr"]
    save_model = config["save_model"]

    torch.manual_seed(42)

    # world_size / rank come from Ray's distributed context, not env vars
    world_size = train.get_context().get_world_size()
    rank = train.get_context().get_world_rank()
    local_rank = train.get_context().get_local_rank()

    device = ray.train.torch.get_device()

    per_gpu_batch_size = global_batch_size // world_size
    assert per_gpu_batch_size > 0, (
        f"Global batch size ({global_batch_size}) must be >= world_size ({world_size})"
    )

    if rank == 0:
        print(f"[INFO] Using {world_size} GPUs")
        print(f"[INFO] Global batch size: {global_batch_size} | Per-GPU: {per_gpu_batch_size}")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_dataset = datasets.MNIST("../../datasets/data", train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST("../../datasets/data", train=False, download=False, transform=transform)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=per_gpu_batch_size, pin_memory=True)
    test_loader = DataLoader(test_dataset, sampler=test_sampler, batch_size=per_gpu_batch_size, pin_memory=True)

    # prepare_data_loader wraps the loader so batches are auto-moved to the
    # correct device; it keeps the DistributedSampler you passed in.
    train_loader = ray.train.torch.prepare_data_loader(train_loader)
    test_loader = ray.train.torch.prepare_data_loader(test_loader)

    model = MnistModel(input_shape=1, hidden_units=10, output_shape=10)
    # prepare_model moves the model to the right device and wraps it in DDP
    model = ray.train.torch.prepare_model(model)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, epoch, device)
        test_metrics = test_one_epoch(model, test_loader, loss_fn, epoch, device)

        metrics = {"epoch": epoch, **train_metrics, **test_metrics}

        if rank == 0:
            print(
                f"Epoch [{epoch}] | "
                f"Train-Loss: {train_metrics['train_loss']:.4f} | "
                f"Train-Acc: {train_metrics['train_acc']:.2f}% | "
                f"Train-Time: {train_metrics['train_time']:.2f}s || "
                f"Test-Loss: {test_metrics['test_loss']:.4f} | "
                f"Test-Acc: {test_metrics['test_acc']:.2f}% | "
                f"Test-Time: {test_metrics['test_time']:.2f}s"
            )

        # Report metrics (and optionally a checkpoint) back to the driver.
        checkpoint = None
        if save_model and epoch == epochs and rank == 0:
            import os
            import tempfile
            from ray.train import Checkpoint

            with tempfile.TemporaryDirectory() as tmp_dir:
                torch.save(
                    model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
                    os.path.join(tmp_dir, "mnist_ddp_model.pth"),
                )
                checkpoint = Checkpoint.from_directory(tmp_dir)
                train.report(metrics, checkpoint=checkpoint)
        else:
            train.report(metrics)


def main():
    parser = argparse.ArgumentParser(description="Ray Train MNIST Example")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Global batch size (divided evenly across workers)")
    parser.add_argument("--lr", type=float, default=0.01, help="Base learning rate")
    parser.add_argument("--save-model", action="store_true", help="Save trained model")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of distributed workers (one GPU each)")
    parser.add_argument("--use-gpu", action="store_true", default=True, help="Use GPU for training")
    parser.add_argument("--cpus-per-worker", type=int, default=1, help="Number of CPUs to reserve per worker")
    parser.add_argument("--address", type=str, default=None, help="Ray cluster address (None = start local cluster)")
    args = parser.parse_args()

    ray.init(address=args.address)

    train_loop_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "save_model": args.save_model,
    }

    scaling_config = ScalingConfig(
        num_workers=args.num_workers,
        use_gpu=args.use_gpu,
        resources_per_worker={"CPU": args.cpus_per_worker, "GPU": 1 if args.use_gpu else 0},
    )

    run_config = RunConfig(
        name="mnist_ray_train",
        checkpoint_config=CheckpointConfig(num_to_keep=1),
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=train_loop_config,
        scaling_config=scaling_config,
        run_config=run_config,
        torch_config=TorchConfig(backend="nccl" if args.use_gpu else "gloo"),
    )

    result = trainer.fit()

    print("\n[INFO] Training complete.")
    print(f"[INFO] Final metrics: {result.metrics}")
    if result.checkpoint:
        print(f"[INFO] Checkpoint saved at: {result.checkpoint.path}")

    ray.shutdown()


if __name__ == "__main__":
    main()
