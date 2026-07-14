import os
import gzip
import struct
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from flax.training import train_state

# ── Data Loading ──────────────────────────────────────────────────────────────

def load_mnist(data_dir="./data/MNIST/raw"):
    def read_images(path):
        with gzip.open(path, 'rb') as f:
            magic, n, h, w = struct.unpack('>IIII', f.read(16))
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h*w).astype(np.float32) / 255.0

    def read_labels(path):
        with gzip.open(path, 'rb') as f:
            magic, n = struct.unpack('>II', f.read(8))
            return np.frombuffer(f.read(), dtype=np.uint8)

    X_train = read_images(os.path.join(data_dir, 'train-images-idx3-ubyte.gz'))
    y_train = read_labels(os.path.join(data_dir, 'train-labels-idx1-ubyte.gz'))
    X_test  = read_images(os.path.join(data_dir, 't10k-images-idx3-ubyte.gz'))
    y_test  = read_labels(os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz'))

    return (X_train, y_train), (X_test, y_test)

def batch_iter(X, y, batch_size=128, shuffle=True):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X) - batch_size + 1, batch_size):
        b = idx[i:i+batch_size]
        yield X[b], y[b]

# ── Model ─────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x, training=False):
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        x = nn.Dropout(0.3)(x, deterministic=not training)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x

# ── Train State ───────────────────────────────────────────────────────────────

def create_train_state(rng, learning_rate=1e-3):
    model = MLP()
    params = model.init(rng, jnp.ones([1, 784]))['params']
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

# ── Train / Eval Steps ────────────────────────────────────────────────────────

@jax.jit
def train_step(state, batch_x, batch_y, dropout_rng):
    def loss_fn(params):
        logits = state.apply_fn(
            {'params': params}, batch_x,
            training=True,
            rngs={'dropout': dropout_rng}
        )
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch_y).mean()
        return loss, logits

    (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    acc = jnp.mean(jnp.argmax(logits, axis=-1) == batch_y)
    return state, loss, acc

@jax.jit
def eval_step(state, batch_x, batch_y):
    logits = state.apply_fn({'params': state.params}, batch_x, training=False)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch_y).mean()
    acc = jnp.mean(jnp.argmax(logits, axis=-1) == batch_y)
    return loss, acc

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',     type=int,   default=10)
    parser.add_argument('--batch_size', type=int,   default=128)
    parser.add_argument('--lr',         type=float, default=1e-3)
    parser.add_argument('--data_dir',   type=str,   default='./data/MNIST/raw')
    parser.add_argument('--output_dir', type=str,   default='./output')
    args = parser.parse_args()

    print(f"JAX version : {jax.__version__}")
    print(f"Devices     : {jax.devices()}")

    os.makedirs(args.output_dir, exist_ok=True)

    (X_train, y_train), (X_test, y_test) = load_mnist(args.data_dir)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    rng = jax.random.PRNGKey(42)
    rng, init_rng = jax.random.split(rng)
    state = create_train_state(init_rng, args.lr)

    for epoch in range(1, args.epochs + 1):
        # Train
        train_losses, train_accs = [], []
        for bx, by in batch_iter(X_train, y_train, args.batch_size):
            rng, dropout_rng = jax.random.split(rng)
            bx = jnp.array(bx)
            by = jnp.array(by)
            state, loss, acc = train_step(state, bx, by, dropout_rng)
            train_losses.append(float(loss))
            train_accs.append(float(acc))

        # Eval
        eval_losses, eval_accs = [], []
        for bx, by in batch_iter(X_test, y_test, args.batch_size, shuffle=False):
            loss, acc = eval_step(state, jnp.array(bx), jnp.array(by))
            eval_losses.append(float(loss))
            eval_accs.append(float(acc))

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {np.mean(train_losses):.4f}  acc: {np.mean(train_accs):.4f} | "
            f"Val loss: {np.mean(eval_losses):.4f}  acc: {np.mean(eval_accs):.4f}"
        )

    print("Done. Model trained successfully.")

if __name__ == '__main__':
    main()
