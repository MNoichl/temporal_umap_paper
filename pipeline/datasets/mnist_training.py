"""New MNIST probability trajectories using Quinn et al.'s InPCA CNN setup.

This is a modern Keras adaptation, not the authors' unreleased probabilities.
The default minibatch is 256 rather than the notebook's 3,000 images.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import keras
import numpy as np
import tensorflow as tf

from .common import download, save_dataset, sha256

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SOURCE_COMMIT = "4b0156060991ee072236c2cb71742f6e681e1489"
SOURCE_URL = f"https://github.com/katnquinn/Playing_WithTensorFlow/blob/{SOURCE_COMMIT}/MNIST%20Tensor%20Flow.ipynb"
CHECKPOINTS = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]


def build_classifier():
    def parameters():
        return dict(kernel_initializer=keras.initializers.TruncatedNormal(stddev=.1),
                    bias_initializer=keras.initializers.Constant(.1))
    inputs = keras.Input((28, 28, 1))
    hidden = inputs
    for channels in (32, 64):
        hidden = keras.layers.Conv2D(channels, 5, padding="same", activation="relu", **parameters())(hidden)
        hidden = keras.layers.MaxPool2D(2, padding="same")(hidden)
    hidden = keras.layers.Flatten()(hidden)
    hidden = keras.layers.Dense(1024, activation="relu", **parameters())(hidden)
    hidden = keras.layers.Dropout(.5)(hidden)
    outputs = keras.layers.Dense(10, activation="softmax", **parameters())(hidden)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-4, epsilon=1e-8),
                  loss="sparse_categorical_crossentropy")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    parser.add_argument("--output", type=Path, default=Path("data/processed/mnist_training"))
    args = parser.parse_args()
    checkpoints = sorted(set(args.checkpoints))
    if not checkpoints or checkpoints[0] != 0 or args.batch_size < 1:
        raise ValueError("Include the untrained checkpoint 0 and use a positive batch size")
    keras.utils.set_random_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    raw = download(URL, "data/raw/mnist/mnist.npz")
    with np.load(raw) as source:
        # Match the old TensorFlow tutorial's first-5,000 validation split.
        train_x = source["x_train"][5000:, ..., None].astype(np.float32) / 255
        train_y = source["y_train"][5000:]
        test_x = source["x_test"][..., None].astype(np.float32) / 255
        test_y = source["y_test"]
    classifier = build_classifier()
    snapshots, accuracies = [], []
    def snapshot(step):
        probabilities = np.concatenate([classifier(test_x[start:start + 512], training=False).numpy()
                                        for start in range(0, len(test_x), 512)])
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid classifier probabilities")
        snapshots.append(probabilities)
        accuracy = float(np.mean(probabilities.argmax(1) == test_y))
        accuracies.append(dict(step=step, test_accuracy=accuracy))
        # Preserve intermediate observations if a long training run is interrupted.
        np.savez_compressed(args.output / "checkpoint_probabilities.npz", probabilities=np.stack(snapshots),
                            steps=np.array([row["step"] for row in accuracies]), labels=test_y)
        print(f"Captured step {step}: {len(test_x):,} fixed test images, accuracy {accuracy:.4f}", flush=True)
    snapshot(0)
    class Snapshots(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            step = int(self.model.optimizer.iterations.numpy())
            if step in checkpoints:
                snapshot(step)
            elif step % 100 == 0:
                print(f"Training step {step}/{checkpoints[-1]}", flush=True)
    training = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(len(train_x), seed=args.seed).repeat().batch(args.batch_size)
    classifier.fit(training, epochs=1, steps_per_epoch=checkpoints[-1], callbacks=[Snapshots()], verbose=0)
    image_ids = np.arange(len(test_x))
    save_dataset(args.output, dict(X=np.concatenate(snapshots).astype(np.float32),
        time=np.repeat(checkpoints, len(test_x)).astype(float), label=np.tile(test_y, len(checkpoints)).astype(str),
        entity_id=np.tile(image_ids, len(checkpoints)), probe_indices=image_ids), dict(
        dataset="MNIST InPCA-inspired CNN probability trajectories", source_url=URL, raw_sha256=sha256(raw),
        literature="Quinn et al., PNAS 2019, DOI 10.1073/pnas.1817218116", literature_url="https://sethna.lassp.cornell.edu/Sloppy/LearningDigitsInPCA.html",
        training_source_url=SOURCE_URL, training_source_commit=SOURCE_COMMIT,
        experiment_status="New run adapting the authors' TensorFlow-1 CNN to Keras; original probability pickles are not released in the inspected repositories.",
        architecture="Conv2D(32,5x5,SAME,ReLU) -> MaxPool(2) -> Conv2D(64,5x5,SAME,ReLU) -> MaxPool(2) -> Dense(1024,ReLU) -> Dropout(0.5) -> Dense(10,softmax)",
        representation="10-dimensional softmax probabilities, as in the InPCA MNIST example; no InPCA projection used as input",
        initialization="Independent truncated-normal kernels, stddev 0.1; all biases 0.1",
        training_images=len(train_x), validation_images=5000, probe_images=len(test_x), checkpoints=checkpoints,
        training_batch_size=args.batch_size, original_notebook_batch_size=3000,
        training_optimizer="Adam, learning rate 0.0001, epsilon 1e-8", seed=args.seed,
        deviations="Keras/TF2 implementation, seeded new weights and shuffling, reduced minibatch, 12 specified checkpoints; no claim of bitwise or training-budget replication.",
        time_semantics="Number of completed classifier optimizer steps; the same held-out image is observed at each checkpoint.",
        checkpoint_accuracy=accuracies, labels_used_for_representation_learning=True, labels_used_for_embedding_training=False,
        evaluation_note="Transductive embedding comparison; future held-out splits must group all checkpoints of each image identity.",
    ))
    classifier.save(args.output / "classifier.keras")


if __name__ == "__main__":
    main()
