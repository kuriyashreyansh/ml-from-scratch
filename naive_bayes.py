import numpy as np
from collections import Counter
docs = [("win money now", 1), ("free money offer", 1), ("win a free prize", 1),
        ("meeting at noon", 0), ("lunch at noon", 0), ("project meeting notes", 0)]

def train_nb(docs):
    vocab = sorted({w for text, _ in docs for w in text.split()})
    counts = {0: Counter(), 1: Counter()}
    n_docs = {0: 0, 1: 0}
    for text, label in docs:
        counts[label].update(text.split())
        n_docs[label] += 1
    priors = {c: n_docs[c] / len(docs) for c in (0, 1)}
    return vocab, counts, priors

def predict(text, vocab, counts, priors):
    V = len(vocab)
    scores = {}
    for c in (0, 1):
        total = sum(counts[c].values())
        score = np.log(priors[c])
        for w in text.split():
            if w in vocab:
                score += np.log((counts[c][w] + 1) / (total + V))
        scores[c] = score
    return max(scores, key=scores.get)