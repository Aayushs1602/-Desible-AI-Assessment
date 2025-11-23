import random
import re
from collections import defaultdict
from .utils import clean_and_tokenize

class TrigramModel:
    def __init__(self):
        # Nested dict: counts[w1][w2][w3] = count
        self.counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    def fit(self, text):
        tokenized_sentences = clean_and_tokenize(text)
        for sentence in tokenized_sentences:
            for i in range(len(sentence) - 2):
                w1, w2, w3 = sentence[i], sentence[i+1], sentence[i+2]
                self.counts[w1][w2][w3] += 1

    def generate(self, max_length=50):
        w1, w2 = '<s>', '<s>'
        result = []
        for _ in range(max_length):
            next_words = self.counts[w1][w2]
            if not next_words:
                break
            words, weights = zip(*next_words.items())
            w3 = random.choices(words, weights=weights)[0]
            if w3 == '</s>':
                break
            result.append(w3)
            w1, w2 = w2, w3
        return ' '.join(result)
