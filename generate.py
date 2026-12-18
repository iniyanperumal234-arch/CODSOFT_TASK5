"""Generate text using the trained character-level PyTorch LSTM."""
from pathlib import Path
import argparse
import json
import torch
from torch import nn

BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "outputs"

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, dropout=0.30):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        return self.fc(self.dropout(x))

def load_model():
    model_path = OUTPUT_DIR / "text_generator.pt"
    vocab_path = OUTPUT_DIR / "vocabulary.json"
    if not model_path.exists() or not vocab_path.exists():
        raise FileNotFoundError("Trained model files are missing. Run `python train.py` first.")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = CharLSTM(
        checkpoint["vocab_size"],
        checkpoint["embedding_dim"],
        checkpoint["hidden_size"],
        checkpoint.get("dropout", 0.30),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vocab["characters"], int(vocab["sequence_length"])

def generate_text(seed, length=300, temperature=0.8, top_k=5):
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("Please enter a starting phrase.")
    if not 1 <= int(length) <= 2000:
        raise ValueError("Length must be between 1 and 2000 characters.")
    if not 0.1 <= float(temperature) <= 2.0:
        raise ValueError("Temperature must be between 0.1 and 2.0.")
    if int(top_k) < 0:
        raise ValueError("Top-k must be zero or a positive number.")

    model, chars, seq_len = load_model()
    char_to_id = {char: idx for idx, char in enumerate(chars)}
    normalized_seed = seed.lower()
    unknown = sorted(set(ch for ch in normalized_seed if ch not in char_to_id))
    if unknown:
        shown = ", ".join(repr(ch) for ch in unknown)
        raise ValueError(
            f"These characters are not in the model vocabulary: {shown}. "
            "Use lowercase English letters, spaces, and punctuation supported by the training data."
        )

    generated = list(normalized_seed)
    encoded = [char_to_id[ch] for ch in generated]
    with torch.no_grad():
        for _ in range(int(length)):
            context = encoded[-seq_len:]
            if len(context) < seq_len:
                context = [encoded[0]] * (seq_len - len(context)) + context
            logits = model(torch.tensor([context], dtype=torch.long))[0, -1]
            logits = logits / float(temperature)

            k = min(int(top_k), len(chars)) if top_k else 0
            if k:
                values, indices = torch.topk(logits, k)
                probabilities = torch.softmax(values, dim=-1)
                next_id = indices[torch.multinomial(probabilities, 1)].item()
            else:
                probabilities = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probabilities, 1).item()

            encoded.append(next_id)
            generated.append(chars[next_id])
    return "".join(generated)

def main():
    parser = argparse.ArgumentParser(description="Generate text with a character-level LSTM.")
    parser.add_argument("--seed", default="machine learning")
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        print(generate_text(args.seed, args.length, args.temperature, args.top_k))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    main()
