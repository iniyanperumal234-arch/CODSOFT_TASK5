# Project Report: Character-Level Text Generation using RNN/LSTM

## Abstract
This project implements a character-level text generator using a Long Short-Term Memory (LSTM) network. The model is trained on a text corpus and learns to predict the next character in a sequence. After training, it generates new text from a user-provided starting phrase.

## Problem statement
Writing systems can learn statistical patterns in text and use those patterns to predict likely continuations. The aim of this project is to demonstrate sequence learning and text generation with a recurrent neural network.

## Objectives
1. Prepare a text corpus for character-level learning.
2. Build an LSTM model for next-character prediction.
3. Train and validate the model.
4. Generate text using a seed phrase.
5. Provide command-line and browser-based ways to use the model.

## Methodology
The corpus is converted into lowercase text. Each unique character is mapped to an integer. Overlapping sequences of fixed length are created; each input sequence is paired with the same sequence shifted by one character. An embedding layer maps IDs to vectors, an LSTM learns sequence patterns, and a dense layer predicts character scores. The model is trained with sparse categorical cross-entropy and the Adam optimizer.

## Tools and technologies
- Python
- TensorFlow / Keras
- NumPy
- Streamlit

## Modules
- `train.py`: prepares data, trains and validates the LSTM, and saves artifacts.
- `generate.py`: loads the saved model and generates text.
- `app.py`: provides a simple interactive browser interface.
- `training_text.txt`: sample training corpus.

## Expected output
Given a starting phrase, the trained model appends predicted characters to produce a text continuation. The exact output varies because character sampling is probabilistic.

## Evaluation
Training and validation loss and character-level accuracy are saved to `outputs/training_metrics.json` after successful training. Actual values must be filled into the final submission only after running the training script.

## Conclusion
The project demonstrates how an LSTM can learn character patterns and generate text one character at a time. The quality of generated text depends strongly on the size and diversity of the training corpus. The system is an educational text-generation model, not a handwriting-image generator.

## Future enhancement
Use a larger corpus, compare recurrent architectures, improve text quality evaluation, and deploy the application online.
