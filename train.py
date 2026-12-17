"""Train a character-level LSTM text generator using TensorFlow/Keras."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "training_text.txt"
OUTPUT_DIR = BASE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SEQUENCE_LENGTH = 60
BATCH_SIZE = 64
EPOCHS = 20
EMBEDDING_DIM = 64
LSTM_UNITS = 128
VALIDATION_FRACTION = 0.10
SEED = 42

def main():
    tf.keras.utils.set_random_seed(SEED)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training text not found: {DATA_PATH}")

    text = DATA_PATH.read_text(encoding="utf-8").lower()
    text = text.replace("\r\n", "\n")
    if len(text) < SEQUENCE_LENGTH + 2:
        raise ValueError("training_text.txt must contain at least 62 characters.")

    chars = sorted(set(text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    encoded = np.array([char_to_id[char] for char in text], dtype=np.int32)

    # Create overlapping input/target windows so the model learns from
    # every character position rather than only non-overlapping chunks.
    sequence_ds = tf.data.Dataset.from_tensor_slices(encoded)
    sequence_ds = sequence_ds.window(SEQUENCE_LENGTH + 1, shift=1, drop_remainder=True)
    sequence_ds = sequence_ds.flat_map(lambda window: window.batch(SEQUENCE_LENGTH + 1))
    sequence_ds = sequence_ds.map(
        lambda chunk: (chunk[:-1], chunk[1:]),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    total_sequences = sum(1 for _ in sequence_ds)
    if total_sequences < 2:
        raise ValueError("Not enough text to create training sequences.")

    validation_count = max(1, int(total_sequences * VALIDATION_FRACTION))
    validation_ds = sequence_ds.take(validation_count).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    training_ds = (
        sequence_ds.skip(validation_count)
        .shuffle(min(total_sequences, 10000), seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQUENCE_LENGTH,)),
        tf.keras.layers.Embedding(len(chars), EMBEDDING_DIM),
        tf.keras.layers.LSTM(LSTM_UNITS, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(chars))
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["sparse_categorical_accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=OUTPUT_DIR / "best_text_generator.keras",
            monitor="val_loss", save_best_only=True
        )
    ]

    print(f"Characters in corpus: {len(text):,}")
    print(f"Unique characters: {len(chars)}")
    print(f"Training sequences: {total_sequences - validation_count:,}")
    print(f"Validation sequences: {validation_count:,}")
    history = model.fit(
        training_ds,
        validation_data=validation_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save(OUTPUT_DIR / "text_generator.keras")
    (OUTPUT_DIR / "vocabulary.json").write_text(
        json.dumps({"characters": chars, "sequence_length": SEQUENCE_LENGTH}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    metrics = {
        "epochs_completed": len(history.history["loss"]),
        "final_training_loss": float(history.history["loss"][-1]),
        "final_validation_loss": float(history.history["val_loss"][-1]),
        "final_training_accuracy": float(history.history["sparse_categorical_accuracy"][-1]),
        "final_validation_accuracy": float(history.history["val_sparse_categorical_accuracy"][-1]),
        "training_characters": len(text),
        "unique_characters": len(chars),
        "sequences": total_sequences
    }
    (OUTPUT_DIR / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("\nTraining completed. Model and vocabulary saved in the outputs folder.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
