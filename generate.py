"""Generate text using a trained character-level LSTM."""
from pathlib import Path
import argparse
import json
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "outputs"

def generate_text(seed, length, temperature, top_k=0):
    model_path = OUTPUT_DIR / "text_generator.keras"
    vocab_path = OUTPUT_DIR / "vocabulary.json"
    if not model_path.exists() or not vocab_path.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")

    vocabulary = json.loads(vocab_path.read_text(encoding="utf-8"))
    chars = vocabulary["characters"]
    sequence_length = int(vocabulary["sequence_length"])
    char_to_id = {char: index for index, char in enumerate(chars)}
    unknown = [char for char in seed.lower() if char not in char_to_id]
    if unknown:
        raise ValueError("Seed contains characters not present in the training corpus: " + repr(unknown))

    model = tf.keras.models.load_model(model_path)
    generated = list(seed.lower())
    encoded = [char_to_id[char] for char in generated]

    for _ in range(length):
        context = encoded[-sequence_length:]
        if len(context) < sequence_length:
            context = [encoded[0]] * (sequence_length - len(context)) + context
        logits = model(np.array([context], dtype=np.int32), training=False)[0, -1]
        logits = logits / max(temperature, 0.05)
        if top_k and top_k < len(chars):
            values, indices = tf.math.top_k(logits, k=top_k)
            sampled = tf.random.categorical(tf.expand_dims(values, 0), 1)[0, 0]
            next_id = int(indices[sampled])
        else:
            next_id = int(tf.random.categorical(tf.expand_dims(logits, 0), 1)[0, 0])
        encoded.append(next_id)
        generated.append(chars[next_id])
    return "".join(generated)

def main():
    parser = argparse.ArgumentParser(description="Generate text with the trained LSTM model.")
    parser.add_argument("--seed", default="machine learning", help="Starting text")
    parser.add_argument("--length", type=int, default=300, help="Number of new characters")
    parser.add_argument("--temperature", type=float, default=0.8, help="Creativity (lower is safer)")
    parser.add_argument("--top-k", type=int, default=0, help="Optional top-k sampling; 0 disables it")
    args = parser.parse_args()
    if args.length < 1 or args.length > 5000:
        parser.error("--length must be between 1 and 5000")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0")
    print(generate_text(args.seed, args.length, args.temperature, args.top_k))

if __name__ == "__main__":
    main()
