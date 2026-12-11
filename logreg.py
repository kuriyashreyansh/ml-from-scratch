import numpy as np
import copy
rng = np.random.default_rng(0)
n = 200
X0 = rng.normal([-1, -1], 1.0, (n // 2, 2))
X1 = rng.normal([1, 1], 1.0, (n // 2, 2))
X = np.vstack([X0, X1])
y = np.hstack([np.zeros(n // 2), np.ones(n // 2)])
X = np.hstack([np.ones((n, 1)), X])   # first column of 1s is the bias term

def sigmoid(z):
    return 1/(1+np.exp(-z))
def logloss(X,w,y):
    z=X@w
    p=sigmoid(z)
    return np.mean(-(y*np.log(p)+(1-y)*np.log(1-p)))
def grad(X,w,y):
    p=sigmoid(X@w)
    return X.T@(p-y)/len(y)
def num_grad(X,w,y,eps=1e-5):
    g=w.copy()
    for i in range(len(w)):
        w_plus=copy.deepcopy(w)
        w_minus=copy.deepcopy(w)
        w_plus[i]=w[i]+eps
        w_minus[i]=w[i]-eps
        g[i]=(logloss(X,w_plus,y)-logloss(X,w_minus,y))/(2*eps)
    return g
def train(X, y, lr=0.1, steps=1000):
    w = np.zeros(X.shape[1])
    for t in range(steps):
        w = w - lr * grad(X,w,y)
        if t % 100 == 0:
            print(t, logloss(X, w, y))
    return w

if __name__=="__main__":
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
