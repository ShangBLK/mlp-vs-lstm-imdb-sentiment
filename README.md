# Performance Comparison of MLP and LSTM Models for Movie Sentiment Classification

This project evaluates two neural network architectures—Multilayer Perceptron (MLP) and Long Short-Term Memory (LSTM)—on the IMDB Large Movie Review Dataset. Built for CSC 578: Neural Networks and Deep Learning at DePaul University, it compares how each model handles sentiment classification using two input strategies: TF-IDF vectors and pretrained GloVe embeddings.

## Objective

- Classify movie reviews as **positive** or **negative**
- Compare two neural architectures:
  - **MLP** using non-sequential TF-IDF input
  - **LSTM** using sequential GloVe-embedded input
- Evaluate model performance using:
  - Accuracy, Precision, Recall, F1 Score
  - Confusion matrices
  - ROC curves and AUC scores
  - Loss curves

## Project Structure

```text
mlp-vs-lstm-imdb-sentiment/
├── data/
│   ├── IMDB Dataset.csv               # Raw labeled review data
│   ├── X_test_mlp.npy                 # TF-IDF test set
│   ├── Y_test_mlp.npy                 # TF-IDF labels
│   ├── X_test_lstm.npy                # LSTM padded test sequences
│   └── Y_test_lstm.npy                # LSTM labels
│
├── models/
│   ├── glove.6B.100d.txt              # Pretrained GloVe embeddings
│   ├── mlp_model_log4.pt              # Trained MLP weights
│   ├── lstm_model_log13.pt            # Trained LSTM weights
│   ├── embedding_matrix.npy           # Final embedding matrix
│   ├── vocab.json                     # Word-to-index mapping
│   └── tfidf_vectorizer.pkl           # Saved TF-IDF vectorizer
│
├── notebooks/
│   └── Final_Submission_Notebook.ipynb  # Full evaluation notebook
│
├── figures/
│   ├── mlp_loss_plot.png
│   ├── lstm_loss_plot.png
│   ├── fig_mlp_confusion_matrix.png
│   ├── fig_lstm_confusion_matrix.png
│   └── fig_roc_mlp_lstm.png
│
├── paper/
│   └── final_report.pdf               # Report submitted for CSC 578

├── .gitattributes                     # Git LFS rules
├── .gitignore
└── README.md
```
## Setup Instructions

### Requirements

- Python 3.8+
- Jupyter Notebook
- PyTorch
- Git LFS (for large files)

### Installation

Install required packages:

```bash
pip install numpy pandas matplotlib scikit-learn nltk torch
```

Download the NLTK tokenizer:

```python
import nltk
nltk.download('punkt')
```

If large files (e.g., models, embeddings) are missing:

```bash
git lfs install
git lfs pull
```

## How to Run

Open and run the notebook:

```text
notebooks/Final_Submission_Notebook.ipynb
```

This notebook loads all saved assets (models, embeddings, TF-IDF vectorizer, and vocab) to reproduce evaluation results **without retraining**.

## Outputs

- Classification reports for MLP and LSTM  
- Training vs. validation loss visualizations  
- Confusion matrices  
- ROC curves and AUC scores  
- Final performance comparison

## Key Techniques

- **TF-IDF + MLP**: Fast, non-sequential baseline classifier  
- **GloVe + LSTM**: Context-aware, sequence-based classification  
- **Packed Sequences**: Enables efficient LSTM handling of variable-length input  
- **Early Stopping**: Prevents overfitting during training

## License

This repository was developed for educational use as part of a graduate AI course at DePaul University. Reuse is permitted for academic or instructional purposes with appropriate credit.

## Author

**Shang Andrews**  
Graduate Student, Artificial Intelligence  
DePaul University  
GitHub: [ShangBLK](https://github.com/ShangBLK)
