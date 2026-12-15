import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    rng = np.random.default_rng(seed=42)
    W = rng.normal(loc=0, scale=0, size=(X.shape[-1] ))
    b = rng.normal(loc=0, scale=0, size=(1,))
    # Write code here
    y = y.reshape(-1, )
    for step in range(steps):
        h =  X@W +  b
        probs = _sigmoid(h)
        needed_probs = np.where(y==1, probs, 1-probs)
        log_probs = np.log(needed_probs)
        loss = -1/len(X) *log_probs

        dZ = probs.copy()
        dZ -= y 

        dZ = dZ/y.size

        dW = X.T @ dZ
        db = dZ.sum(axis = 0)

        W -= dW * lr
        b -= db*lr 

    return W, b

        
        
    