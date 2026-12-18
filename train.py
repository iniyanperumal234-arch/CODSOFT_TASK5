"""Train a regularized character-level LSTM language model."""
from pathlib import Path
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "training_text.txt"
OUTPUT_DIR = BASE / "outputs"

# Moderate model capacity for this educational-sized corpus.
SEQ_LEN = 40
BATCH_SIZE = 256
MAX_EPOCHS = 70
EMBED_DIM = 24
HIDDEN_SIZE = 48
DROPOUT = 0.25
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.0001
PATIENCE = 8
TRAIN_STRIDE = 10
SEED = 42

class SequenceDataset(Dataset):
    """Create next-character examples without storing every overlapping window."""
    def __init__(self, encoded, seq_len, stride=1):
        self.data = torch.tensor(encoded, dtype=torch.long)
        self.seq_len = seq_len
        self.starts = list(range(0, max(0, len(self.data) - seq_len), stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        chunk = self.data[start:start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]

class CharLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_SIZE, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        return self.fc(self.dropout(x))

def evaluate(model, loader, criterion, vocab_size):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            n = y.numel()
            loss_sum += loss.item() * n
            correct += (logits.argmax(-1) == y).sum().item()
            count += n
    return loss_sum / max(count, 1), correct / max(count, 1)

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    # Avoid excessive CPU thread overhead on small sequence workloads.
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = DATA_PATH.read_text(encoding="utf-8").lower().replace("\r\n", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or ch.isprintable())
    if len(text) < SEQ_LEN * 3:
        raise ValueError(f"Training corpus must contain at least {SEQ_LEN * 3} characters.")

    chars = sorted(set(text))
    char_to_id = {ch: idx for idx, ch in enumerate(chars)}
    encoded = [char_to_id[ch] for ch in text]
    split = int(len(encoded) * 0.90)
    train_part = encoded[:split]
    # Include preceding context for the first validation target, without training on it.
    val_part = encoded[split - SEQ_LEN:]
    train_ds = SequenceDataset(train_part, SEQ_LEN, TRAIN_STRIDE)
    val_ds = SequenceDataset(val_part, SEQ_LEN, 1)
    if not len(train_ds) or not len(val_ds):
        raise ValueError("Not enough text to create training and validation sequences.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    model = CharLSTM(len(chars))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    criterion = nn.CrossEntropyLoss()

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    print(
        f"Characters: {len(text):,} | Vocabulary: {len(chars)} | "
        f"Train windows: {len(train_ds):,} | Validation windows: {len(val_ds):,}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_chars = 0
        correct = 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits.reshape(-1, len(chars)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            n = y.numel()
            total_loss += loss.item() * n
            total_chars += n
            correct += (logits.argmax(-1) == y).sum().item()

        train_loss = total_loss / max(total_chars, 1)
        train_accuracy = correct / max(total_chars, 1)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, len(chars))
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "training_loss": train_loss,
            "validation_loss": val_loss,
            "training_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"train acc {train_accuracy:.3f} | val acc {val_accuracy:.3f}"
        )

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping: validation loss did not improve for {PATIENCE} epochs.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    best_row = history[best_epoch - 1]

    checkpoint = {
        "state_dict": model.state_dict(),
        "vocab_size": len(chars),
        "embedding_dim": EMBED_DIM,
        "hidden_size": HIDDEN_SIZE,
        "dropout": DROPOUT,
        "sequence_length": SEQ_LEN,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, OUTPUT_DIR / "text_generator.pt")
    (OUTPUT_DIR / "vocabulary.json").write_text(
        json.dumps({"characters": chars, "sequence_length": SEQ_LEN},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metrics = {
        "framework": "PyTorch",
        "architecture": "Embedding + LSTM + Dropout + Linear",
        "training_characters": len(text),
        "unique_characters": len(chars),
        "training_sequences": len(train_ds),
        "validation_sequences": len(val_ds),
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "best_training_loss": best_row["training_loss"],
        "best_validation_accuracy": best_row["validation_accuracy"],
        "best_training_accuracy": best_row["training_accuracy"],
        "configuration": {
            "sequence_length": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "embedding_dim": EMBED_DIM,
            "hidden_size": HIDDEN_SIZE,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "early_stopping_patience": PATIENCE,
            "training_window_stride": TRAIN_STRIDE,
            "random_seed": SEED,
        },
        "epoch_history": history,
        "notes": (
            "Metrics are measured on a sequential held-out validation segment. "
            "Character accuracy is not the same as sentence quality. Review generated "
            "samples and use a larger, task-relevant corpus for stronger language quality."
        ),
    }
    (OUTPUT_DIR / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(
        f"\nSaved best checkpoint from epoch {best_epoch}. "
        f"Best validation loss: {best_val:.4f}"
    )

if __name__ == "__main__":
    main()
