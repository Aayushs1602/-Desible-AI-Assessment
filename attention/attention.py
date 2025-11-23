# attention/attention.py
import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.
    
    Args:
        Q: numpy array of shape (..., seq_len_q, depth)
        K: numpy array of shape (..., seq_len_k, depth)
        V: numpy array of shape (..., seq_len_v, depth_v), usually seq_len_k == seq_len_v
        mask: (optional) numpy array broadcastable to (..., seq_len_q, seq_len_k)
              Contains 1s in positions to mask (0 allowed positions).
    
    Returns:
        output: numpy array of shape (..., seq_len_q, depth_v) -- the attended values
        attention_weights: numpy array of shape (..., seq_len_q, seq_len_k)
    """
    # Calculate the dot products: shape (..., seq_len_q, seq_len_k)
    dk = Q.shape[-1]
    scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(dk)
    
    # Apply mask if provided (assume mask==1 at positions to *mask out*)
    if mask is not None:
        # Mask out by setting scores to very negative before softmax
        scores = np.where(mask, -1e9, scores)
    
    # Softmax along the last axis (seq_len_k) to get attention weights
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Weighted sum of values
    output = np.matmul(attention_weights, V)
    return output, attention_weights
