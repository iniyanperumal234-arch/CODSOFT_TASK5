from pathlib import Path
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent
text = (BASE / "training_text.txt").read_text(encoding="utf-8").lower()
chars = sorted(set(text))
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = np.array(chars)
encoded = np.array([char_to_id[ch] for ch in text], dtype=np.int32)

seq_len = 60
dataset = tf.data.Dataset.from_tensor_slices(encoded)
sequences = dataset.batch(seq_len + 1, drop_remainder=True)
dataset = sequences.map(lambda chunk: (chunk[:-1], chunk[1:]))
dataset = dataset.shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(len(chars), 64),
    tf.keras.layers.LSTM(128, return_sequences=True),
    tf.keras.layers.Dense(len(chars))
])
model.compile(optimizer="adam",
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit(dataset, epochs=10)

def generate(seed="machine", count=300, temperature=0.8):
    ids = [char_to_id.get(c, 0) for c in seed.lower()]
    output = list(seed.lower())
    for _ in range(count):
        x = tf.constant([ids[-seq_len:]], dtype=tf.int32)
        logits = model(x, training=False)[:, -1, :] / temperature
        next_id = int(tf.random.categorical(logits, 1)[0, 0])
        ids.append(next_id)
        output.append(id_to_char[next_id])
    return "".join(output)

print("\\nGenerated text:\\n")
print(generate())
model.save(BASE / "text_generator.keras")
