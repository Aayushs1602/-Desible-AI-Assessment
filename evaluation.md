# Evaluation

## Trigram Language Model Design Summary

### N-Gram Count Storage
I stored trigram counts using nested Python dictionaries for clarity and flexibility. Specifically, I used:
```python
counts[w1][w2][w3] = count
```
This structure makes it easy to increment counts during training and retrieve distributions efficiently during generation. I chose `defaultdict` to simplify initialization.

### Text Cleaning, Padding, and Unknown Words
- **Cleaning**: Input text is converted to lowercase and stripped of punctuation using regular expressions. Sentences are split on punctuation (`.`, `!`, `?`) and newlines are normalized to spaces.
- **Padding**: Each sentence is padded with two start-of-sentence tokens (`<s> <s>`) and one end-of-sentence token (`</s>`). This ensures I can form complete trigrams even at sentence boundaries.
- **Unknown Words**: For this initial version, unknown words were not explicitly handled because I train and generate from the same corpus. Future versions could replace rare words with an `<unk>` token during training.

### Generate Function and Sampling
The `generate` function:
1. Initializes with `<s>, <s>` as the starting context.
2. Looks up possible next words and their counts from `counts[w1][w2]`.
3. Uses `random.choices()` with these counts as weights to select the next word probabilistically.
4. Continues until it generates `</s>` or hits a maximum token limit.

This approach produces different (but valid) outputs each time, reflecting the learned distributions rather than deterministic rules.

### Additional Design Decisions
- **Code Modularity**: Cleaning/tokenization is separated into a utility function in `utils.py` for reuse and testing.
- **Testing**: Included unit tests with `pytest` to verify trigram counting, generation with valid output, and edge cases like empty or very short inputs.
- **Project Structure**: The code is organized under `src/` and `tests/` to maintain separation of logic and validation. 

This implementation balances readability, correctness, and extensibility while meeting the core requirements of the assignment.

## Task 2: Scaled Dot-Product Attention (Optional)

### Implementation Summary
Iimplemented the `scaled_dot_product_attention(Q, K, V, mask=None)` function using only NumPy, as required. The formula used is:

\[ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \]

- **Inputs**: Three numpy arrays — `Q`, `K`, `V`, with an optional mask.
- **Computation**:
  - The dot product between `Q` and the transpose of `K` is scaled by \(\sqrt{d_k}\).
  - If a mask is provided, it sets the masked logits to a large negative value to suppress them in softmax.
  - Softmax is computed row-wise.
  - The output is calculated by multiplying the attention weights with `V`.

