# Character-Level Text Generation using RNN/LSTM

## 1. Project overview
This project demonstrates character-level language generation using a Long Short-Term Memory (LSTM) neural network. The model learns character patterns from a text corpus and predicts one character at a time to continue a supplied seed.

**Important scope:** This project generates ordinary digital text. It does not create handwriting images, imitate a person's handwriting, or reproduce pen strokes. Those tasks require a different dataset and model.

## 2. Main features
- Character-level text preprocessing and vocabulary creation.
- LSTM model with an embedding layer and dropout.
- Overlapping sequence creation for training examples.
- Training and validation datasets.
- Early stopping and best-model checkpointing.
- Text generation with temperature and optional top-k sampling.
- Command-line generation and a simple Streamlit browser interface.
- Saved model, vocabulary, and training metrics.

## 3. Folder structure
```text
Character_Level_Text_Generation_Submission/
├── app.py
├── generate.py
├── train.py
├── training_text.txt
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── outputs/
    └── .gitkeep
```
After training, the `outputs/` folder will contain the trained Keras model, vocabulary, best checkpoint, and training metrics.

## 4. Requirements
- Python 3.10 or 3.11 recommended.
- TensorFlow 2.13 or later.
- NumPy.
- Streamlit (for the browser interface).

## 5. Installation
Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Train the model
```bash
python train.py
```
The script reads `training_text.txt`, creates character sequences, trains the LSTM, evaluates validation loss, and saves the model and vocabulary in `outputs/`.

## 7. Generate text from the terminal
Run training once before generation:
```bash
python generate.py --seed "machine learning" --length 300 --temperature 0.8
```

Optional top-k sampling:
```bash
python generate.py --seed "artificial intelligence" --length 250 --temperature 0.7 --top-k 5
```

## 8. Open the browser application
```bash
streamlit run app.py
```
Enter a starting phrase, select the output length and creativity, and click **Generate text**. You can download the generated result as a text file.

## 9. How the model works
1. The input corpus is converted to lowercase.
2. Every unique character is assigned a numeric ID.
3. The text is divided into overlapping sequences.
4. The input sequence is used to predict the next character at every position.
5. The embedding layer converts character IDs into vectors.
6. The LSTM learns relationships in the sequence.
7. The dense layer produces scores for the next character.
8. Sampling selects a character and appends it to the generated text.

## 10. Evaluation
The training script records training loss, validation loss, and character-level accuracy in `outputs/training_metrics.json`. It also uses early stopping and saves the best validation checkpoint.

Do not report numerical results until you have run `python train.py` on your computer. The final metrics depend on the installed TensorFlow version and the corpus used.

## 11. Limitations and future improvements
- The included corpus is a small educational sample, so generated text may be repetitive or grammatically incorrect.
- A larger, legally usable and diverse text corpus can improve generation quality.
- Character-level models learn spelling patterns but do not necessarily understand meaning.
- Future work can compare LSTM with GRU or Transformer models and evaluate results on a larger held-out corpus.

## 12. Troubleshooting
- **Model not found:** Run `python train.py` before `python generate.py` or `streamlit run app.py`.
- **Seed has unknown characters:** Use characters that occur in `training_text.txt`, or add those characters to the corpus and retrain.
- **TensorFlow installation issue:** Use a supported Python version (recommended Python 3.10/3.11) and follow the TensorFlow installation guide for your operating system.
