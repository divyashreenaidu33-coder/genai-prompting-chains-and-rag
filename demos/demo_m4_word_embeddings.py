"""
Module 4 Demo - Word embeddings (GloVe, 50 numbers per word)

GloVe gives every word ONE fixed vector of 50 numbers, learned from Wikipedia text.
Words used in similar sentences end up with similar vectors.
Cosine similarity measures how close two vectors point: 1 = same direction, 0 = unrelated.

The vectors for the 40,000 most common words are in data/glove/ (glove_50d_vectors.npy, glove_50d_words.txt).

Run:
  python demos/demo_m4_word_embeddings.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load the word vectors
# --------------------------------------------
vectors = np.load(os.path.join(DATA, "glove/glove_50d_vectors.npy"))
with open(os.path.join(DATA, "glove/glove_50d_words.txt"), encoding="utf-8") as f:
    words = f.read().split("\n")
index = {}                               # word -> its row number in the vectors table
for row, word in enumerate(words):
    index[word] = row

print(f"{len(words)} words, {vectors.shape[1]} numbers each")
print("doctor =", np.round(vectors[index["doctor"]][:8], 2), "... (first 8 of 50)\n")

lengths = np.linalg.norm(vectors, axis=1)    # the length of every word vector, worked out once


def cosine(word_a, word_b):
    a, b = vectors[index[word_a]], vectors[index[word_b]]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest(vector, n=5, skip=()):
    """The n words whose vectors point most in the same direction as `vector`."""
    scores = vectors.dot(vector) / (lengths * np.linalg.norm(vector))    # cosine with all 40,000 words at once
    results = []
    for row in np.argsort(scores)[::-1]:     # rows from highest score to lowest
        if words[row] not in skip:
            results.append((words[row], round(float(scores[row]), 3)))
        if len(results) == n:
            break
    return results


# --------------------------------------------
# STEP 2: Equivalent words are close, unrelated words are not
# --------------------------------------------
PAIRS = [("doctor", "physician"), ("doctor", "nurse"), ("medicine", "drug"), ("hospital", "clinic"),
         ("disease", "illness"), ("fever", "temperature"), ("doctor", "banana"), ("medicine", "football")]

print("Cosine similarity")
for a, b in PAIRS:
    print(f"  {a:>9} - {b:<12} {cosine(a, b):.3f}")

print("\nNearest words to 'doctor'  :", nearest(vectors[index["doctor"]], skip={"doctor"}))
print("Nearest words to 'medicine':", nearest(vectors[index["medicine"]], skip={"medicine"}))

# --------------------------------------------
# STEP 3: Directions carry meaning: king - man + woman
# --------------------------------------------
result = vectors[index["king"]] - vectors[index["man"]] + vectors[index["woman"]]
print("\nking - man + woman is closest to:", nearest(result, skip={"king", "man", "woman"}))

# --------------------------------------------
# STEP 4: One word, one vector - whatever the sentence
# --------------------------------------------
print("\n'bank' has a single vector, so it must sit between its meanings:")
for other in ["money", "loan", "river", "shore"]:
    print(f"  bank - {other:<6} {cosine('bank', other):.3f}")
print("  'river bank' and 'Bank of India' both get exactly this one vector.")

# --------------------------------------------
# STEP 5: Picture it - similar words land together
# --------------------------------------------
GROUPS = {
    "health": ["doctor", "nurse", "hospital", "patient", "medicine", "clinic"],
    "money": ["bank", "loan", "cash", "credit", "deposit", "insurance"],
    "royalty": ["king", "queen", "throne", "royal", "palace", "crown"],
}
plot_words, rows = [], []
for group in GROUPS.values():
    for word in group:
        plot_words.append(word)
        rows.append(vectors[index[word]])

# Squeeze 50 numbers down to 2, only to draw the picture (principal component analysis):
# keep the two directions in which these words differ the most.
X = np.array(rows)
X = X - X.mean(axis=0)
_, _, directions = np.linalg.svd(X, full_matrices=False)
xy = X.dot(directions[:2].T)

colors = {"health": "tab:green", "money": "tab:blue", "royalty": "tab:red"}
for group_name, group in GROUPS.items():
    for word in group:
        x, y = xy[plot_words.index(word)]
        plt.scatter(x, y, color=colors[group_name])
        plt.annotate(word, (x, y), fontsize=11)
plt.title("GloVe 50-d word vectors in 2-D: similar words land together")
plt.show()
