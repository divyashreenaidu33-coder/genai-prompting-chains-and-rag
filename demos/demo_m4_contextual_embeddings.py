"""
Module 4 Demo - Attention-based (contextual) embeddings (BERT, 768 numbers per word)

Trainer demo in class. To run it yourself later: pip install -r requirements-demo.txt

BERT has two kinds of vectors for every word:
  1. its embedding table  - one fixed vector per token, like GloVe
  2. its output vectors   - built with attention, so each word is mixed with the words around it
We take the word "bank" from four sentences and compare its vectors with cosine similarity.

The first run downloads bert-base-uncased (about 440 MB) from Hugging Face.

Run:
  python demos/demo_m4_contextual_embeddings.py
"""
import torch
from transformers import AutoTokenizer, AutoModel, logging

logging.set_verbosity_error()      # hide the model loading report

# --------------------------------------------
# STEP 1: Load the pretrained BERT model
# --------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased").eval()

SENTENCES = [
    "He sat on the river bank and watched the boats.",
    "The boat drifted slowly towards the bank of the river.",
    "I took a home loan from Bank of India.",
    "She deposited the cash at the bank this morning.",
]

# --------------------------------------------
# STEP 2: Get the vectors of "bank" in each sentence
# --------------------------------------------
table_vectors, attention_vectors = [], []
for sentence in SENTENCES:
    inputs = tokenizer(sentence, return_tensors="pt")
    position = inputs["input_ids"][0].tolist().index(tokenizer.convert_tokens_to_ids("bank"))
    with torch.no_grad():
        output = model(**inputs)
    table_vectors.append(model.embeddings.word_embeddings.weight[inputs["input_ids"][0][position]])
    attention_vectors.append(output.last_hidden_state[0][position])

print(f"Each vector has {attention_vectors[0].shape[0]} numbers\n")

# --------------------------------------------
# STEP 3: Compare with cosine similarity
# --------------------------------------------
def show(title, vecs):
    """Print a table: the cosine of every "bank" vector with every other one."""
    print(title)
    print("        S1    S2    S3    S4")
    for i, a in enumerate(vecs, 1):
        line = f"  S{i}  "
        for b in vecs:
            line += f"{torch.cosine_similarity(a, b, dim=0).item():6.2f}"
        print(line)
    print()


for i, s in enumerate(SENTENCES, 1):
    print(f"S{i}: {s}")
print()

show("Embedding table (no context): 'bank' is the same everywhere", table_vectors)
show("After attention (with context): river banks match, money banks match", attention_vectors)
