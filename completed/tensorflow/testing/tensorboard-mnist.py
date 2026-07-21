
import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import argparse

# ── ResBlock ────────────────────────────────────────────────────────────────
class ResBlock(layers.Layer):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = layers.Conv2D(channels, 3, padding="same", use_bias=False)
        self.bn1   = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(channels, 3, padding="same", use_bias=False)
        self.bn2   = layers.BatchNormalization()
        self.relu  = layers.ReLU()

    def call(self, x, training=False):
        residual = x
        x = self.relu(self.bn1(self.conv1(x), training=training))
        x = self.bn2(self.conv2(x), training=training)
        return self.relu(x + residual)


# ── Model ───────────────────────────────────────────────────────────────────
class MnistModel(Model):
    def __init__(self, hidden_units=64, output_shape=10):
        super().__init__()

        # Stem
        self.stem_conv = layers.Conv2D(hidden_units, 3, padding="same", use_bias=False)
        self.stem_bn   = layers.BatchNormalization()
        self.stem_relu = layers.ReLU()

        # Stage 1 — hidden_units channels, 4 ResBlocks
        self.stage1 = [ResBlock(hidden_units) for _ in range(4)]

        # Stage 2 — 2x channels, downsample, 4 ResBlocks
        self.down1      = layers.Conv2D(hidden_units * 2, 3, strides=2, padding="same", use_bias=False)
        self.down1_bn   = layers.BatchNormalization()
        self.down1_relu = layers.ReLU()
        self.stage2     = [ResBlock(hidden_units * 2) for _ in range(4)]

        # Stage 3 — 4x channels, downsample, 4 ResBlocks
        self.down2      = layers.Conv2D(hidden_units * 4, 3, strides=2, padding="same", use_bias=False)
        self.down2_bn   = layers.BatchNormalization()
        self.down2_relu = layers.ReLU()
        self.stage3     = [ResBlock(hidden_units * 4) for _ in range(4)]

        # Classifier
        self.gap     = layers.GlobalAveragePooling2D()
        self.fc1     = layers.Dense(256, activation="relu")
        self.dropout = layers.Dropout(0.3)
        self.fc2     = layers.Dense(output_shape)

    def call(self, x, training=False):
        x = self.stem_relu(self.stem_bn(self.stem_conv(x), training=training))
        for block in self.stage1:
            x = block(x, training=training)
        x = self.down1_relu(self.down1_bn(self.down1(x), training=training))
        for block in self.stage2:
            x = block(x, training=training)
        x = self.down2_relu(self.down2_bn(self.down2(x), training=training))
        for block in self.stage3:
            x = block(x, training=training)
        x = self.gap(x)
        x = self.fc1(x)
        x = self.dropout(x, training=training)
        return self.fc2(x)

# ── Data loading ─────────────────────────────────────────────────────────────
def load_mnist_from_disk(data_dir, verbose=True):
    try:
        import struct

        def read_images(path):
            with open(path, "rb") as f:
                _, n, r, c = struct.unpack(">IIII", f.read(16))
                return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r, c)

        def read_labels(path):
            with open(path, "rb") as f:
                struct.unpack(">II", f.read(8))
                return np.frombuffer(f.read(), dtype=np.uint8)

        raw = os.path.join(data_dir, "MNIST", "raw")
        x_train = read_images(os.path.join(raw, "train-images-idx3-ubyte"))
        y_train = read_labels(os.path.join(raw, "train-labels-idx1-ubyte"))
        x_test  = read_images(os.path.join(raw, "t10k-images-idx3-ubyte"))
        y_test  = read_labels(os.path.join(raw, "t10k-labels-idx1-ubyte"))
        if verbose:
            print("[INFO] Loaded MNIST from PyTorch raw files")

    except Exception as e:
        if verbose:
            print(f"[WARN] Could not read raw files ({e}), falling back to keras")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    mean, std = 0.1307, 0.3081
    x_train = ((x_train.astype(np.float32) / 255.0) - mean) / std
    x_test  = ((x_test.astype(np.float32)  / 255.0) - mean) / std
    x_train = x_train[..., np.newaxis]
    x_test  = x_test[...,  np.newaxis]

    return (x_train, y_train), (x_test, y_test)


# ── Step functions (no @tf.function — strategy.run handles tracing) ──────────
# NOTE: loss_fn now uses Reduction.SUM (per-replica sum), and we manually
# divide by the GLOBAL batch size here. This is the correct pattern for
# tf.distribute.Strategy custom training loops — SUM_OVER_BATCH_SIZE /
# AUTO reduction is not allowed and will raise a ValueError.
def train_step(model, x, y, loss_fn, optimizer, global_batch_size):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        per_example_loss = loss_fn(y, logits)
        loss = per_example_loss / tf.cast(global_batch_size, per_example_loss.dtype)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    preds = tf.argmax(logits, axis=1, output_type=tf.int32)
    acc   = tf.reduce_mean(tf.cast(tf.equal(preds, tf.cast(y, tf.int32)), tf.float32))
    return loss, acc


def test_step(model, x, y, loss_fn, global_batch_size):
    logits = model(x, training=False)
    per_example_loss = loss_fn(y, logits)
    loss = per_example_loss / tf.cast(global_batch_size, per_example_loss.dtype)
    preds  = tf.argmax(logits, axis=1, output_type=tf.int32)
    acc    = tf.reduce_mean(tf.cast(tf.equal(preds, tf.cast(y, tf.int32)), tf.float32))
    return loss, acc


# ── Multi-node setup (Slurm → TF_CONFIG) ──────────────────────────────────────
# run.sh resolves the Slurm node list to hostnames on the *host* (the container
# has no `scontrol`) and passes it in as TF_WORKER_HOSTS. One task per node
# (--ntasks-per-node=1), so SLURM_PROCID is this node's rank == TF worker index.
def setup_multi_worker_tf_config():
    worker_hosts = os.environ.get("TF_WORKER_HOSTS")
    if not worker_hosts or int(os.environ.get("SLURM_NNODES", "1")) <= 1:
        return False
    port = os.environ.get("TF_WORKER_PORT", "29500")
    workers = [f"{h}:{port}" for h in worker_hosts.split(",")]
    os.environ["TF_CONFIG"] = json.dumps({
        "cluster": {"worker": workers},
        "task": {"type": "worker", "index": int(os.environ["SLURM_PROCID"])},
    })
    return True


def _is_chief(task_type, task_id):
    # Mirrors the pattern from the TF multi-worker training guide: with only
    # "worker"-type tasks (no explicit "chief"), worker 0 acts as chief.
    return task_type is None or task_type == "chief" or (task_type == "worker" and task_id == 0)


def _write_filepath(filepath, task_type, task_id):
    # Non-chief workers must still call model.save() (it's a collective op
    # under MultiWorkerMirroredStrategy) but must write into their own
    # subdirectory, or they'll clobber the chief's output. The temp dir is
    # nested under dirpath (never equal to it) so the caller can safely
    # rmtree() exactly that subdirectory afterwards.
    if _is_chief(task_type, task_id):
        return filepath
    dirpath, base = os.path.dirname(filepath), os.path.basename(filepath)
    return os.path.join(dirpath, f"worker_temp_{task_id}", base)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TensorFlow MirroredStrategy MNIST")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden",     type=int, default=64)
    parser.add_argument("--data-dir",   type=str, default="./data")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--log-dir",    type=str, default="./logs",
                         help="Root directory for TensorBoard event files")
    parser.add_argument("--run-name",   type=str, default=None,
                         help="Optional run name under --log-dir (defaults to a timestamp)")
    args = parser.parse_args()

    # ── Strategy ─────────────────────────────────────────────────────────────
    is_multi_node = setup_multi_worker_tf_config()
    strategy = (
        tf.distribute.MultiWorkerMirroredStrategy()
        if is_multi_node
        else tf.distribute.MirroredStrategy()
    )
    if is_multi_node:
        task_type = strategy.cluster_resolver.task_type
        task_id   = strategy.cluster_resolver.task_id
    else:
        task_type, task_id = None, 0
    is_chief = _is_chief(task_type, task_id)
    if is_chief:
        print(f"[INFO] Multi-node: {is_multi_node} | task_type={task_type} task_id={task_id} "
              f"| chief={is_chief} | replicas_in_sync={strategy.num_replicas_in_sync}")

    # ── TensorBoard setup ──────────────────────────────────────────────────
    # SLURM_JOB_ID (shared across all workers) keeps run_name identical
    # everywhere; a per-process timestamp would drift between workers.
    run_name = args.run_name or os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")
    train_logdir = os.path.join(args.log_dir, run_name, "train")
    test_logdir  = os.path.join(args.log_dir, run_name, "test")
    if is_chief:
        train_summary_writer = tf.summary.create_file_writer(train_logdir)
        test_summary_writer  = tf.summary.create_file_writer(test_logdir)
        print(f"[INFO] TensorBoard logs: {os.path.join(args.log_dir, run_name)}")
        print(f"[INFO] View with: tensorboard --logdir {args.log_dir}")
    else:
        # Only the chief writes; other workers get a no-op writer so the
        # shared code below doesn't need per-worker branching.
        train_summary_writer = tf.summary.create_noop_writer()
        test_summary_writer  = tf.summary.create_noop_writer()

    # ── Data ─────────────────────────────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_mnist_from_disk(args.data_dir, verbose=is_chief)

    global_batch = args.batch_size

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(10000)
        .batch(global_batch, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(global_batch, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )

    train_dist = strategy.experimental_distribute_dataset(train_ds)
    test_dist  = strategy.experimental_distribute_dataset(test_ds)

    # ── Model, loss, optimizer inside strategy scope ──────────────────────────
    with strategy.scope():
        model   = MnistModel(hidden_units=args.hidden, output_shape=10)
        # Reduction.SUM is required for custom training loops under
        # tf.distribute.Strategy. We manually normalize by global_batch
        # inside train_step/test_step above.
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
                      from_logits=True,
                      reduction=tf.keras.losses.Reduction.SUM)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

        # ── Build model weights + log graph, still inside strategy.scope() ──
        # IMPORTANT: Conv2D/BatchNormalization layers build their weights
        # lazily on first call. If that first call happens outside
        # strategy.scope(), the resulting variables won't be recognized as
        # "created in this strategy" and Adam's colocate_vars_with() will
        # raise a ValueError later. So this trace/build call must stay
        # inside the `with strategy.scope():` block.
        sample_x, _ = next(iter(train_ds.take(1)))
        tf.summary.trace_on(graph=True, profiler=False)
        _ = model(sample_x, training=False)
        with train_summary_writer.as_default():
            tf.summary.trace_export(name="model_graph", step=0)
        tf.summary.trace_off()

    # ── Distributed wrappers (only these get @tf.function) ───────────────────
    @tf.function
    def dist_train_step(x, y):
        per_loss, per_acc = strategy.run(
            train_step, args=(model, x, y, loss_fn, optimizer, global_batch)
        )
        # per_loss is already normalized by global_batch_size on each replica,
        # so SUM across replicas gives the correct mean loss over the full
        # global batch. Using MEAN here would double-normalize and understate
        # the loss by a factor of num_replicas.
        loss = strategy.reduce(tf.distribute.ReduceOp.SUM, per_loss, axis=None)
        acc  = strategy.reduce(tf.distribute.ReduceOp.MEAN, per_acc,  axis=None)
        return loss, acc

    @tf.function
    def dist_test_step(x, y):
        per_loss, per_acc = strategy.run(
            test_step, args=(model, x, y, loss_fn, global_batch)
        )
        loss = strategy.reduce(tf.distribute.ReduceOp.SUM, per_loss, axis=None)
        acc  = strategy.reduce(tf.distribute.ReduceOp.MEAN, per_acc,  axis=None)
        return loss, acc

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):

        t0 = time.time()
        train_loss, train_acc, steps = 0.0, 0.0, 0
        for x_batch, y_batch in train_dist:
            loss, acc = dist_train_step(x_batch, y_batch)
            train_loss += float(loss)
            train_acc  += float(acc)
            steps += 1
        epoch_train_loss = train_loss / steps
        epoch_train_acc  = train_acc / steps
        epoch_train_time = time.time() - t0
        if is_chief:
            print(f"Epoch [{epoch}] | Train Loss: {epoch_train_loss:.4f} | "
                  f"Acc: {100*epoch_train_acc:.2f}% | Time: {epoch_train_time:.2f}s")

        t0 = time.time()
        test_loss, test_acc, steps = 0.0, 0.0, 0
        for x_batch, y_batch in test_dist:
            loss, acc = dist_test_step(x_batch, y_batch)
            test_loss += float(loss)
            test_acc  += float(acc)
            steps += 1
        epoch_test_loss = test_loss / steps
        epoch_test_acc  = test_acc / steps
        epoch_test_time = time.time() - t0
        if is_chief:
            print(f"Epoch [{epoch}] | Test  Loss: {epoch_test_loss:.4f} | "
                  f"Acc: {100*epoch_test_acc:.2f}% | Time: {epoch_test_time:.2f}s")

        # ── TensorBoard scalar logging ──────────────────────────────────────
        with train_summary_writer.as_default():
            tf.summary.scalar("loss", epoch_train_loss, step=epoch)
            tf.summary.scalar("accuracy", epoch_train_acc, step=epoch)
            tf.summary.scalar("epoch_time_sec", epoch_train_time, step=epoch)
            tf.summary.scalar("learning_rate", optimizer.learning_rate, step=epoch)

        with test_summary_writer.as_default():
            tf.summary.scalar("loss", epoch_test_loss, step=epoch)
            tf.summary.scalar("accuracy", epoch_test_acc, step=epoch)
            tf.summary.scalar("epoch_time_sec", epoch_test_time, step=epoch)

        train_summary_writer.flush()
        test_summary_writer.flush()

    if args.save_model:
        # Under MultiWorkerMirroredStrategy, model.save() is a collective op —
        # every worker must call it (or the chief hangs waiting), but only
        # the chief's copy is the real one; others save-then-discard.
        save_path = _write_filepath("/code/mnist_tf_model", task_type, task_id)
        model.save(save_path)
        if is_chief:
            print(f"[INFO] Model saved to {save_path}")
        else:
            tf.io.gfile.rmtree(os.path.dirname(save_path))


if __name__ == "__main__":
    main()
