import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x = np.asarray(x)
    randoms = rng.uniform(low = 0.0, high = 1.0, size=x.shape)
    mask = randoms >= p
    out = x*mask/(1-p)
        
    return out, mask/(1-p)
    