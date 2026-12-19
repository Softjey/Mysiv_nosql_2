import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, models

INPUT_PARQUET = 'data/arxiv_subset.parquet'
OUTPUT_EMBEDDINGS = 'embeddings/embeddings.npy'
MODEL_NAME = 'allenai/specter2_base'
BATCH_SIZE = 64

# The model card takes the first token ([CLS]) as the paper embedding, so CLS pooling is set explicitly.
# SentenceTransformer(MODEL_NAME) alone would add mean pooling for a plain transformers checkpoint.
transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode='cls')
model = SentenceTransformer(modules=[transformer, pooling])

df = pd.read_parquet(INPUT_PARQUET)

# SPECTER2 was trained on "title [SEP] abstract" pairs
texts = (df['title'] + ' [SEP] ' + df['abstract']).tolist()

embeddings = model.encode(
  texts,
  batch_size=BATCH_SIZE,
  show_progress_bar=True,
  normalize_embeddings=True,
)

print(f'Texts encoded: {len(texts)}')
print(f'Embedding dimension: {embeddings.shape[1]}')
print(f'Norm of the first embedding: {np.linalg.norm(embeddings[0]):.4f}')

os.makedirs(os.path.dirname(OUTPUT_EMBEDDINGS), exist_ok=True)
np.save(OUTPUT_EMBEDDINGS, embeddings)
print(f'Saved to {OUTPUT_EMBEDDINGS}')
