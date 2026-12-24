import numpy as np
from collections import Counter
def make_data(seed=0,n=200):
    rng = np.random.default_rng(seed)
    X0 = rng.normal([-1, -1], 1.0, (n // 2, 2))
    X1 = rng.normal([1, 1], 1.0, (n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n // 2), np.ones(n // 2)])
    X = np.hstack([np.ones((n, 1)), X])   # first column of 1s is the bias term
    return X,y

def sigmoid(z):
    return 0.5 * (1 + np.tanh(z / 2))
def logloss(X,w,y):
    z=X@w
    return np.mean(np.logaddexp(0,z)-y*z)
def grad(X,w,y):
    p=sigmoid(X@w)
    return X.T@(p-y)/len(y)
def num_grad(X,w,y,eps=1e-5):
    g=np.zeros_like(w)
    for i in range(len(w)):
        w_plus=w.copy()
        w_minus=w.copy()
        w_plus[i]=w[i]+eps
        w_minus[i]=w[i]-eps
        g[i]=(logloss(X,w_plus,y)-logloss(X,w_minus,y))/(2*eps)
    return g
def train(X, y, lr=0.1, steps=1000,verbose=True):
    w = np.zeros(X.shape[1])
    for t in range(steps):
        w = w - lr * grad(X,w,y)
        if verbose and t % 100 == 0:
            print(t, logloss(X, w, y))
    return w
def perceptron(X, y, lr=1.0, epochs=20):
    w = np.zeros(X.shape[1])
    for ep in range(epochs):
        mistakes = 0
        for i in range(len(y)):
            y_hat = int(np.dot(X[i],w)>= 0)
            if y_hat != y[i]:
                w = w + lr *(y[i]-y_hat)* X[i]
                mistakes += 1
        print(ep, mistakes)
    return w
def pocket_perceptron(X, y, lr=1.0, epochs=20):
    w = np.zeros(X.shape[1])
    best_w, best_err = w.copy(), len(y)
    for ep in range(epochs):
        for i in range(len(y)):
            y_hat = int(np.dot(X[i], w) >= 0)
            if y_hat != y[i]:
                w = w + lr * (y[i] - y_hat) * X[i]
        err = np.sum((X @ w >= 0).astype(int) != y)
        if err < best_err:
            best_w, best_err = w, err
    return best_w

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


if __name__=="__main__":
    X,y=make_data()

    w = train(X, y)
    pred = (sigmoid(X @ w) > 0.5).astype(int)
    print(np.mean(pred == y))
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(alpha=1e-6, fit_intercept=False).fit(X, y)
    print(clf.coef_, w)

    w_test = np.array([0.3, -0.5, 0.8])
    a = grad(X, w_test, y)
    b = num_grad(X, w_test, y)
    print(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b)))

    print(sigmoid(0),logloss(X,np.zeros(3),y))

    print(grad(X,np.zeros(3),y).shape)
    print(perceptron(X,y))
    w=perceptron(X,y)
    pred=(X@w>=0).astype(int)
    print(np.mean(pred==y))
    q=pocket_perceptron(X,y)
    print(np.mean((X@q>=0).astype(int)==y))
    vocab, counts, priors=train_nb(docs)
    print(predict("free money",vocab, counts, priors))
    print(predict("noon meeting",vocab, counts, priors))
    print(predict("banana",vocab, counts, priors))