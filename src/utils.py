# This file is optional.
# You can add any utility functions you need for your implementation here.
import re

def clean_and_tokenize(text):
    """
    Cleans input text and returns a list of padded, tokenized sentences.
    Each sentence is lowercased, stripped of punctuation, and padded with <s> and </s>.

    Args:
        text (str): Raw input text.

    Returns:
        List[List[str]]: Tokenized and padded sentences.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\\s\\.?!]', '', text)
    sentences = re.split(r'[.?!]', text)
    tokenized = []
    for sentence in sentences:
        tokens = sentence.strip().split()
        if tokens:
            tokenized.append(['<s>', '<s>'] + tokens + ['</s>'])
    return tokenized
