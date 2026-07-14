
import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import argparse

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))  # skip connection


class MnistModel(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()

        # Stem — expand channels
        self.stem = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(inplace=True),
        )

        # Stage 1 — hidden_units channels, 4 ResBlocks
        self.stage1 = nn.Sequential(*[ResBlock(hidden_units) for _ in range(4)])

        # Stage 2 — 2x channels, downsample, 4 ResBlocks
        self.downsample1 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(*[ResBlock(hidden_units * 2) for _ in range(4)])

        # Stage 3 — 4x channels, downsample, 4 ResBlocks
        self.downsample2 = nn.Sequential(
            nn.Conv2d(hidden_units * 2, hidden_units * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_units * 4),
            nn.ReLU(inplace=True),
        )
        self.stage3 = nn.Sequential(*[ResBlock(hidden_units * 4) for _ in range(4)])

        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_units * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, output_shape),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.downsample1(x)
        x = self.stage2(x)
        x = self.downsample2(x)
        x = self.stage3(x)
        x = self.classifier(x)
        return x


def train(rank, model, train_loader, loss_fn, optimizer, epoch, device, writer=None):

    start_time = time.time()

    model.train()
    total_loss = 0
    correct = 0
    total_samples = 0

    for x_train, y_train in train_loader:
        x_train, y_train = x_train.to(device), y_train.to(device)

        y_pred = model(x_train)  # Forward pass
        loss = loss_fn(y_pred, y_train)  # Compute loss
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

    if rank == 0:
        print(f"Epoch [{epoch}] | Train-Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}% | Time: {epoch_time:.2f}s")
        if writer is not None:
            writer.add_scalar("Loss/train", avg_loss, epoch)
            writer.add_scalar("Accuracy/train", accuracy, epoch)
            writer.add_scalar("Time/train_epoch_seconds", epoch_time, epoch)


def test(rank, model, test_loader, loss_fn, epoch, device, writer=None):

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

    if rank == 0:
        print(f"Epoch [{epoch}] | Test Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}% | Time: {epoch_time:.2f}s")
        if writer is not None:
            writer.add_scalar("Loss/test", avg_loss, epoch)
            writer.add_scalar("Accuracy/test", accuracy, epoch)
            writer.add_scalar("Time/test_epoch_seconds", epoch_time, epoch)


def setup():
    dist.init_process_group(backend="nccl")

def cleanup():
    dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser(description="PyTorch DDP MNIST Example")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden",     type=int, default=64)
    parser.add_argument("--data-dir",   type=str, default="./data")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--log-dir",    type=str, default="./logs",
                         help="Root directory for TensorBoard event files")
    parser.add_argument("--run-name",   type=str, default=None,
                         help="Optional run name under --log-dir (defaults to a timestamp)")
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank (assigned by torch.distributed.launch)")
    args = parser.parse_args()

    torch.manual_seed(42)

    # Setup the process group
    setup()

    # Get the rank and world size from the environment
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"[INFO] Using {world_size} GPUs")

    # ---- TensorBoard setup (rank 0 only) ----
    writer = None
    if rank == 0:
        run_name = args.run_name or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = os.path.join(args.log_dir, run_name)
        os.makedirs(log_path, exist_ok=True)
        writer = SummaryWriter(log_dir=log_path)
        print(f"[INFO] TensorBoard logging to: {log_path}")
        # log hyperparameters as text
        hparam_str = "\n".join(f"{k}: {v}" for k, v in vars(args).items())
        writer.add_text("hyperparameters", hparam_str, 0)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST(args.data_dir, train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST(args.data_dir, train=False, download=False, transform=transform)

    train_sampler = DistributedSampler(train_dataset)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)

    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, pin_memory=True)
    test_loader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size, pin_memory=True)

    model = MnistModel(input_shape=1, hidden_units=args.hidden, output_shape=10).to(device)
    model = DDP(model, device_ids=[local_rank])

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)  # Important for proper shuffling
        train(rank, model, train_loader, loss_fn, optimizer, epoch, device, writer)
        test(rank, model, test_loader, loss_fn, epoch, device, writer)

        if rank == 0 and writer is not None:
            # log current LR (useful if you later add a scheduler)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
            writer.flush()

    if rank == 0 and args.save_model:
        torch.save(model.module.state_dict(), "mnist_ddp_model.pth")

    if rank == 0 and writer is not None:
        writer.close()

    cleanup()

if __name__ == "__main__":
    main()
