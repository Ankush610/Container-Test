import os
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
def load_mnist_from_disk(data_dir):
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
        print("[INFO] Loaded MNIST from PyTorch raw files")

    except Exception as e:
        print(f"[WARN] Could not read raw files ({e}), falling back to keras")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    mean, std = 0.1307, 0.3081
    x_train = ((x_train.astype(np.float32) / 255.0) - mean) / std
    x_test  = ((x_test.astype(np.float32)  / 255.0) - mean) / std
    x_train = x_train[..., np.newaxis]
    x_test  = x_test[...,  np.newaxis]

    return (x_train, y_train), (x_test, y_test)


# ── Step functions (no @tf.function — strategy.run handles tracing) ──────────
def train_step(model, x, y, loss_fn, optimizer):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss   = loss_fn(y, logits)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    preds = tf.argmax(logits, axis=1, output_type=tf.int32)
    acc   = tf.reduce_mean(tf.cast(tf.equal(preds, tf.cast(y, tf.int32)), tf.float32))
    return loss, acc


def test_step(model, x, y, loss_fn):
    logits = model(x, training=False)
    loss   = loss_fn(y, logits)
    preds  = tf.argmax(logits, axis=1, output_type=tf.int32)
    acc    = tf.reduce_mean(tf.cast(tf.equal(preds, tf.cast(y, tf.int32)), tf.float32))
    return loss, acc


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TensorFlow MirroredStrategy MNIST")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden",     type=int, default=64)
    parser.add_argument("--data-dir",   type=str, default="./data")
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    # ── Strategy ─────────────────────────────────────────────────────────────
    strategy = tf.distribute.MirroredStrategy()
    print(f"[INFO] Number of GPUs: {strategy.num_replicas_in_sync}")

    # ── Data ─────────────────────────────────────────────────────────────────
    (x_train, y_train), (x_test, y_test) = load_mnist_from_disk(args.data_dir)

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
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
                      from_logits=True,
                      reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    # ── Distributed wrappers (only these get @tf.function) ───────────────────
    @tf.function
    def dist_train_step(x, y):
        per_loss, per_acc = strategy.run(train_step, args=(model, x, y, loss_fn, optimizer))
        loss = strategy.reduce(tf.distribute.ReduceOp.MEAN, per_loss, axis=None)
        acc  = strategy.reduce(tf.distribute.ReduceOp.MEAN, per_acc,  axis=None)
        return loss, acc

    @tf.function
    def dist_test_step(x, y):
        per_loss, per_acc = strategy.run(test_step, args=(model, x, y, loss_fn))
        loss = strategy.reduce(tf.distribute.ReduceOp.MEAN, per_loss, axis=None)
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
        print(f"Epoch [{epoch}] | Train Loss: {train_loss/steps:.4f} | "
              f"Acc: {100*train_acc/steps:.2f}% | Time: {time.time()-t0:.2f}s")

        t0 = time.time()
        test_loss, test_acc, steps = 0.0, 0.0, 0
        for x_batch, y_batch in test_dist:
            loss, acc = dist_test_step(x_batch, y_batch)
            test_loss += float(loss)
            test_acc  += float(acc)
            steps += 1
        print(f"Epoch [{epoch}] | Test  Loss: {test_loss/steps:.4f} | "
              f"Acc: {100*test_acc/steps:.2f}% | Time: {time.time()-t0:.2f}s")

    if args.save_model:
        model.save("/code/mnist_tf_model")
        print("[INFO] Model saved to /code/mnist_tf_model")


if __name__ == "__main__":
    main()
