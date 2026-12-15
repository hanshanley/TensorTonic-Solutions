import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    positions = np.arange(seq_len)
    d_model_i = np.arange(d_model)
    exponents =   2*(d_model_i//2) /d_model

    thetas = positions.reshape(-1,1)/(base**exponents.reshape(1, -1))
    
    
    embeddings = np.zeros((seq_len, d_model))
    embeddings[:,0::2] = np.sin(thetas[:, 0::2])
    embeddings[:,1::2] = np.cos(thetas[:, 1::2])

    return embeddings 
    