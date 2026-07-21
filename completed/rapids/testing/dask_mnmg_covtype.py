"""Multi-node, multi-GPU RAPIDS smoke test.

Connects to a Dask cluster (scheduler + dask-cuda-worker on every node),
downloads the UCI Covertype dataset, distributes it across all worker GPUs
as GPU-resident dask.array blocks, and trains a logistic-regression
classifier with a manual mini-batch gradient-descent loop so progress can
be printed epoch by epoch, mirroring the PyTorch DDP MNIST example.
"""

import argparse
import time

import cupy as cp
import dask.array as da
import numpy as np
from dask.distributed import Client
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="RAPIDS Dask-CUDA multi-node MNMG example")
    parser.add_argument("--scheduler", type=str, required=True, help="Dask scheduler address, e.g. tcp://host:8786")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--partitions", type=int, default=0, help="Dask partitions (0 = auto, 4x worker count)")
    parser.add_argument("--lr", type=float, default=0.5, help="Learning rate")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 regularization weight")
    parser.add_argument("--data-dir", type=str, default="/data", help="Dataset cache directory")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def connect(scheduler_address):
    print(f"[INFO] Connecting to Dask scheduler at {scheduler_address} ...", flush=True)
    client = Client(scheduler_address)
    client.wait_for_workers(n_workers=1, timeout=180)

    workers = client.scheduler_info()["workers"]
    gpu_workers = [w for w, info in workers.items() if info.get("resources", {}).get("GPU") or "GPU" in str(info)]
    print("[INFO] Cluster ready:", flush=True)
    print(f"[INFO]   Workers      : {len(workers)}", flush=True)
    for addr, info in workers.items():
        host = info.get("host", "?")
        print(f"[INFO]     - {addr} (host={host}, nthreads={info.get('nthreads')})", flush=True)
    return client


def load_dataset(data_dir, test_size, seed):
    print(f"[INFO] Fetching Covertype dataset (downloads on first run) into {data_dir} ...", flush=True)
    bunch = fetch_covtype(data_home=data_dir, download_if_missing=True, shuffle=True, random_state=seed)
    X = bunch.data.astype(np.float32)
    y = (bunch.target == 2).astype(np.float32)  # binary: most frequent class vs. rest

    # standardize features so gradient descent behaves well
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    print(
        f"[INFO] Dataset ready: {X_train.shape[0]} train rows / {X_test.shape[0]} test rows, "
        f"{X_train.shape[1]} features",
        flush=True,
    )
    return X_train, X_test, y_train, y_test


def to_gpu_dask_array(client, X, y, n_partitions):
    rows_per_part = max(1, len(X) // n_partitions)
    X_d = da.from_array(X, chunks=(rows_per_part, X.shape[1])).map_blocks(cp.asarray)
    y_d = da.from_array(y, chunks=(rows_per_part,)).map_blocks(cp.asarray)
    X_d, y_d = client.persist([X_d, y_d])
    return X_d, y_d


def sigmoid(z):
    return 1 / (1 + da.exp(-z))


def evaluate(X, y, w, b):
    p = sigmoid(X.dot(w) + b)
    eps = 1e-7
    loss = -(y * da.log(p + eps) + (1 - y) * da.log(1 - p + eps)).mean()
    acc = ((p >= 0.5).astype(da.float32) == y).mean()
    loss_c, acc_c = da.compute(loss, acc)
    return float(loss_c), float(acc_c)


def train(X_train, y_train, X_test, y_test, epochs, lr, l2):
    n_features = X_train.shape[1]
    n_train = X_train.shape[0]
    w = cp.zeros(n_features, dtype=cp.float32)
    b = cp.float32(0.0)

    print(f"[INFO] Starting training for {epochs} epochs on {n_train} distributed rows", flush=True)

    for epoch in range(1, epochs + 1):
        start = time.time()

        z = X_train.dot(w) + b
        p = sigmoid(z)
        error = p - y_train

        grad_w = X_train.T.dot(error) / n_train + l2 * w
        grad_b = error.mean()

        grad_w_c, grad_b_c = da.compute(grad_w, grad_b)
        w = w - lr * grad_w_c
        b = b - lr * grad_b_c

        train_loss, train_acc = evaluate(X_train, y_train, w, b)
        test_loss, test_acc = evaluate(X_test, y_test, w, b)
        epoch_time = time.time() - start

        print(
            f"Epoch [{epoch}/{epochs}] | Train-Loss: {train_loss:.4f} | Train-Acc: {train_acc * 100:.2f}% "
            f"| Test-Loss: {test_loss:.4f} | Test-Acc: {test_acc * 100:.2f}% | Time: {epoch_time:.2f}s",
            flush=True,
        )

    return w, b


def main():
    args = parse_args()
    client = connect(args.scheduler)

    n_workers = max(1, len(client.scheduler_info()["workers"]))
    n_partitions = args.partitions if args.partitions > 0 else n_workers * 4

    X_train, X_test, y_train, y_test = load_dataset(args.data_dir, args.test_size, args.seed)

    X_train_d, y_train_d = to_gpu_dask_array(client, X_train, y_train, n_partitions)
    X_test_d, y_test_d = to_gpu_dask_array(client, X_test, y_test, n_partitions)
    print(f"[INFO] Data distributed across {n_partitions} partitions on {n_workers} workers", flush=True)

    w, b = train(X_train_d, y_train_d, X_test_d, y_test_d, args.epochs, args.lr, args.l2)

    final_loss, final_acc = evaluate(X_test_d, y_test_d, w, b)
    print("====================================", flush=True)
    print(f"[RESULT] Final Test-Loss: {final_loss:.4f} | Final Test-Acc: {final_acc * 100:.2f}%", flush=True)
    print("====================================", flush=True)

    client.close()


if __name__ == "__main__":
    main()
