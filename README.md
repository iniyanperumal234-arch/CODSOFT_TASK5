# Character-Level Text Generation (RNN/LSTM)
This project trains a character-level LSTM model to generate new text.

**Important:** This starter generates text characters. It does not draw handwriting images or reproduce pen strokes. Actual handwritten-image generation needs a handwriting image/stroke dataset and a different model.

## Run
```bash
pip install -r requirements.txt
python train.py
```
Training uses a small built-in example text. For better language generation, replace `training_text.txt` with a larger text corpus.
