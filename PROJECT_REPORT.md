# Project Report: Character-Level Text Generation using LSTM

## 1. Objective
The objective is to build an educational text-generation system that predicts and generates text one character at a time using a Long Short-Term Memory (LSTM) neural network.

## 2. Dataset
The project uses `training_text.txt`, an educational corpus of approximately 25,500 characters. It contains material about programming, databases, artificial intelligence, machine learning, neural networks, education, communication, science, the environment, and responsible technology use. The corpus is included with the project and can be extended with additional relevant text.

## 3. Methodology
1. Read the corpus and normalize it to lowercase.
2. Build a sorted vocabulary of unique characters and map each character to an integer.
3. Create input sequences of 40 characters; the target is the following character at each position.
4. Split the corpus sequentially into 90% training text and 10% validation text.
5. Train an Embedding + LSTM + Dropout + Linear model using cross-entropy loss and AdamW.
6. Apply gradient clipping, a learning-rate scheduler, and early stopping based on validation loss.
7. Save the best validation checkpoint, vocabulary, and epoch metrics.
8. Generate text by repeatedly sampling the next character using temperature and optional top-k sampling.

## 4. Model configuration

| Parameter | Value |
|---|---:|
| Sequence length | 40 characters |
| Batch size | 256 |
| Embedding dimension | 24 |
| LSTM hidden size | 48 |
| Dropout | 0.25 |
| Learning rate | 0.002 |
| Weight decay | 0.0001 |
| Maximum epochs | 70 |
| Training window stride | 10 |
| Random seed | 42 |

## 5. Evaluation
The packaged run trained for 70 epochs and saved the checkpoint from the epoch with the lowest validation loss. The best checkpoint was from epoch 70. Training character accuracy was approximately 46.17%, validation character accuracy was approximately 46.09%, and validation loss was approximately 1.7913. The exact values and per-epoch history are stored in `outputs/training_metrics.json`. The validation split is a later contiguous portion of the corpus, so it tests continuation on text not used for parameter updates.

Character-level accuracy indicates how often the next character is predicted correctly. It does not establish that a generated paragraph is coherent, useful, or factually correct. Generated samples should therefore be reviewed manually. In the packaged smoke test, generated text remained imperfect and sometimes incoherent; this is an explicit limitation of the small corpus and compact character-level model.

## 6. Application
The project includes:
- `train.py` for model training and evaluation.
- `generate.py` for command-line text generation.
- `app.py` for an interactive Streamlit interface.
- `outputs/` for the trained checkpoint, vocabulary, and training metrics.

## 7. Improvements made
The corpus was expanded, model capacity was reduced, dropout and weight decay were introduced, gradient clipping and learning-rate scheduling were added, and early stopping now selects the best validation checkpoint. Input validation and user-facing error messages were also improved.

## 8. Limitations and future work
The corpus is still small compared with datasets used to train general-purpose language models. The model learns local character patterns and may produce repetitions, spelling errors, or incomplete sentences. Future work can add a larger, licensed and carefully curated corpus, compare different sequence lengths and architectures, and evaluate generated samples with a documented human review process.

## 9. Conclusion
The project demonstrates the complete workflow of preparing text, training an LSTM character model, evaluating validation performance, saving a checkpoint, and generating text through a command-line tool or web interface. The results are suitable for an educational demonstration and should be interpreted within the stated dataset and model limitations.
