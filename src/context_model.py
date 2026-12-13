"""Символьный контекст кандидата и логистическая регрессия для CPU."""

import math
import random
from collections import Counter

from src.data_io import NONE, VERTICALS


CONTEXT_CHARS = 32
NGRAM_LENGTHS = (2, 3, 4)
MIN_DF = 2
EPOCHS = 12
LEARNING_RATE = 0.15
MODEL_SEED = 43


def candidate_context(text, start, end):
    left = text[max(0, start - CONTEXT_CHARS):start]
    right = text[end:end + CONTEXT_CHARS]
    return " ".join(f"{left}¤{right}".lower().split())


def features(vertical, candidates):
    maximum = max((candidate.value for candidate in candidates), default=None)
    for candidate in candidates:
        context = candidate_context(candidate.text, candidate.start, candidate.end)
        is_maximum = candidate.value == maximum
        yield context, vertical, candidate.has_marker, is_maximum


def ngrams(text):
    for length in NGRAM_LENGTHS:
        for start in range(len(text) - length + 1):
            yield text[start:start + length]


def fit_terms(contexts):
    counts = Counter()
    for context in contexts:
        counts.update(set(ngrams(context)))
    vocabulary = sorted(gram for gram in counts if counts[gram] >= MIN_DF)
    document_count = len(contexts)
    return {
        gram: (index, math.log((1 + document_count) / (1 + counts[gram])) + 1)
        for index, gram in enumerate(vocabulary)
    }


def transform_text(text, terms):
    weighted = []
    for gram, count in Counter(ngrams(text)).items():
        term = terms.get(gram)
        if term is not None:
            index, idf = term
            weighted.append((index, (1 + math.log(count)) * idf))
    norm = math.sqrt(sum(weight * weight for _, weight in weighted))
    return [(index, weight / norm) for index, weight in weighted]


class CharTfidf:
    def __init__(self, examples):
        self.terms = fit_terms([context for context, *_ in examples])
        self.verticals = {
            vertical: len(self.terms) + index
            for index, vertical in enumerate(VERTICALS)
        }
        self.marker_index = len(self.terms) + len(VERTICALS)
        self.maximum_index = self.marker_index + 1
        self.size = self.maximum_index + 1

    def transform(self, example):
        context, vertical, has_marker, is_maximum = example
        vector = transform_text(context, self.terms)
        vector.append((self.verticals[vertical], 1.0))
        if has_marker:
            vector.append((self.marker_index, 1.0))
        if is_maximum:
            vector.append((self.maximum_index, 1.0))
        return vector


class ContextLogisticRegression:
    def __init__(self, examples, labels, *, vectorizer_class=CharTfidf, l2=0.0,
                 fit_intercept=True):
        self.vectorizer = vectorizer_class(examples)
        self.weights = [0.0] * self.vectorizer.size
        self.intercept = 0.0
        samples = [(self.vectorizer.transform(example), label)
                   for example, label in zip(examples, labels, strict=True)]
        rng = random.Random(MODEL_SEED)
        for epoch in range(EPOCHS):
            rate = LEARNING_RATE / math.sqrt(epoch + 1)
            rng.shuffle(samples)
            for vector, label in samples:
                step = rate * (label - self.probability(vector))
                if fit_intercept:
                    self.intercept += step
                if l2:
                    shrink = 1 - rate * l2
                    self.weights = [shrink * weight for weight in self.weights]
                for index, value in vector:
                    self.weights[index] += step * value

    def probability(self, vector):
        score = self.intercept + sum(self.weights[i] * v for i, v in vector)
        if score >= 0:
            return 1 / (1 + math.exp(-score))
        exponent = math.exp(score)
        return exponent / (1 + exponent)

    def rank(self, vertical, candidates):
        return self.rank_examples(candidates, features(vertical, candidates))

    def rank_examples(self, candidates, examples):
        if not candidates:
            return NONE, 0.0
        probabilities = (self.probability(self.vectorizer.transform(example))
                         for example in examples)
        scored = zip(candidates, probabilities, strict=True)
        candidate, probability = max(scored, key=lambda pair: pair[1])
        return candidate.fragment, probability
