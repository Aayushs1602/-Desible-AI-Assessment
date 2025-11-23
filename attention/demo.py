# attention/demo.py
import numpy as np
from attention import scaled_dot_product_attention

def main():
    # Define small example Q, K, V
    # Example: 2 queries, depth 3
    Q = np.array([[1, 0, 0],
                  [0, 1, 0]], dtype=np.float32)  # shape (2,3)
    K = np.array([[1, 0, 0],
                  [0, 1, 0]], dtype=np.float32)  # shape (2,3)
    V = np.array([[1, 0, 0],
                  [10, 0, 0]], dtype=np.float32)  # shape (2,3)
    
    Q = Q[np.newaxis, ...]
    K = K[np.newaxis, ...]
    V = V[np.newaxis, ...]


    # No mask
    output, weights = scaled_dot_product_attention(Q, K, V)
    
    print("Attention weights:\n", weights)
    print("Output:\n", output)

if __name__ == "__main__":
    main()
