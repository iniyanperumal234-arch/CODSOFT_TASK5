# Character-Level Text Generation using LSTM

## Project overview
This project demonstrates character-level language modelling with a PyTorch LSTM. It learns character patterns from a small educational corpus and generates a continuation from a user-provided starting phrase. A Streamlit interface makes the model easy to try in a browser.

> **Important limitation:** This is an educational demonstration, not a production language model. It may generate repetitive, incomplete, or grammatically incorrect text. Generated text should not be treated as verified information.

## Project structure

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
    ├── text_generator.pt
    ├── vocabulary.json
    └── training_metrics.json
```

## Requirements
- Python 3.10 or newer
- PyTorch 2.0 or newer
- Streamlit 1.30 or newer
- NumPy 1.24 or newer

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the project

### 1. Train the model

```bash
python train.py
```

Training reads `training_text.txt`, creates a character vocabulary, trains the LSTM, applies early stopping, and saves the best validation checkpoint and metrics under `outputs/`.

### 2. Generate text in the terminal

```bash
python generate.py --seed "machine learning" --length 200 --temperature 0.8 --top-k 5
```

Arguments:
- `--seed`: starting phrase (default: `machine learning`)
- `--length`: number of new characters (1 to 2000)
- `--temperature`: sampling temperature (0.1 to 2.0)
- `--top-k`: sample from the top k likely characters; use 0 for all characters

The prompt is normalized to lowercase. If it contains a character outside the training vocabulary, the program explains which character is unsupported.

### 3. Run the web application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, enter a starting phrase, choose generation settings, and click **Generate text**. The generated text can be downloaded from the page.

## Model improvements included
- Expanded the educational training corpus to approximately 25,500 characters across computing, AI, education, science, environment, and general topics.
- Reduced model capacity to an embedding size of 24 and an LSTM hidden size of 48. The final run used 70 epochs and a learning rate of 0.002.
- Added dropout (0.25) and AdamW weight decay (0.0001) to help regularize training.
- Added gradient clipping and a learning-rate scheduler.
- Added early stopping and saved the checkpoint with the lowest validation loss.
- Recorded per-epoch training and validation metrics, the best epoch, and hyperparameters.
- Improved input validation and error handling in the generation script and Streamlit app.

## Evaluation
The packaged training run used a sequential 90/10 training-validation split and trained for 70 epochs. The measured values are recorded in `outputs/training_metrics.json`. The final run recorded a validation loss of approximately 1.7913 and validation character accuracy of approximately 46.09% (training character accuracy: approximately 46.17%). Character accuracy measures next-character prediction; it does not directly measure sentence meaning or factual correctness. Generated samples can still be imperfect or incoherent, so always inspect outputs as well as metrics.

## Troubleshooting
- If `outputs/text_generator.pt` or `outputs/vocabulary.json` is missing, run `python train.py`.
- If a prompt contains unsupported characters, use lowercase characters and punctuation found in `training_text.txt`.
- If package installation fails, use a supported Python version and install PyTorch using the official instructions for your operating system.
