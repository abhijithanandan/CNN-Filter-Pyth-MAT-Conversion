import numpy as np

def fit(F, Y, lam=0.0):
    Fb = np.hstack([F, np.ones((F.shape[0], 1))])
    if lam > 0:
        D = Fb.shape[1]
        W = np.linalg.solve(Fb.T @ Fb + lam * np.eye(D), Fb.T @ Y)
    else:
        W = np.linalg.pinv(Fb) @ Y
    return W

def predict(W, F):
    Fb = np.hstack([F, np.ones((F.shape[0], 1))])
    return np.argmax(Fb @ W, axis=1)
