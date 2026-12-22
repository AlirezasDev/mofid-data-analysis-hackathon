# Mofid Securities Data Analysis Hackathon

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ML & NLP](https://img.shields.io/badge/Stack-NumPy%20%7C%20Pandas%20%7C%20scikit--learn-orange.svg)]()

Five independent machine learning, NLP, and signal-processing solutions built for the Mofid Securities Data Analysis Hackathon, each packaged with isolated dependencies and a runnable `submit.py` script.

## Problems & Methodology

| # | Directory | Task | Approach & Core Libraries |
|---|---|---|---|
| 1 | `q1_parallel_universes/` | Linear matrix transformation estimation (`X_train.npy` → `Y_train.npy`) | Pure `NumPy` gradient descent optimization |
| 2 | `q2_spam_detection/` | Email spam classification (`train.csv`, `test.csv`) | Quoted-printable decoding, regex cleaning, TF-IDF + `scikit-learn` classifier |
| 3 | `q3_categorical_cleaning/` | High-cardinality categorical cleaning & prediction | `pandas`, `scikit-learn`, `category-encoders` target/frequency encoding |
| 4 | `q4_autocorrect/` | Probabilistic spelling correction (`shakespeare.txt` corpus) | Zero-dependency Python stdlib unigram language model + edit-distance candidates |
| 5 | `q5_audio_emotion/` | Speech emotion classification (ShEMO-style WAV dataset) | Python `wave` + `NumPy` acoustic feature extraction + `scikit-learn` classifier |

## Evaluation & Results

Each subdirectory contains its own `README.md` with task-specific formulation and output schema.

<!-- TODO: Add cross-validation / leaderboard score summary across Q1–Q5 -->

## Tech Stack & Reproducibility

Each problem has an isolated `requirements.txt` (Q4 requires only the Python standard library):

```bash
git clone https://github.com/AlirezasDev/mofid-data-analysis-hackathon.git
cd mofid-data-analysis-hackathon

# Example: run Q2 spam detection
cd q2_spam_detection
pip install -r requirements.txt
python submit.py
```

## Project Structure

```text
mofid-data-analysis-hackathon/
├── q1_parallel_universes/     # Gradient descent matrix estimation
├── q2_spam_detection/         # NLP spam classification
├── q3_categorical_cleaning/   # Categorical encoding & tabular ML
├── q4_autocorrect/            # Edit-distance probabilistic autocorrect
├── q5_audio_emotion/          # WAV audio emotion classification
└── README.md
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
