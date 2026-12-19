import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models

load_dotenv()

INDEX_NAME = 'arxiv-papers'
MODEL_NAME = 'allenai/specter2_base'
TOP_K = 5

pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])
index = pc.Index(INDEX_NAME)

transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode='cls')
model = SentenceTransformer(modules=[transformer, pooling])

df = pd.read_parquet('data/arxiv_subset.parquet')  # full abstracts
abstracts = df.set_index('id')['abstract']
LATEST_YEAR = int(df['year'].max())


def encode_query(text: str) -> np.ndarray:
  return model.encode(text, normalize_embeddings=True)


def search(query: str, top_k: int = TOP_K, filter: dict | None = None) -> list[dict]:
  response = index.query(
    vector=encode_query(query).astype(float).tolist(),
    top_k=top_k,
    include_metadata=True,
    filter=filter,
  )

  return [{'score': match['score'], **match['metadata']} for match in response['matches']]


def print_results(results: list[dict]) -> None:
  if not results:
    print('  (no results)')

  for rank, result in enumerate(results, start=1):
    snippet = abstracts[result['arxiv_id']][:160]
    print(f'{rank}. [{result["score"]:.4f}] {result["title"]}')
    print(f'   {result["category"]}, {int(result["year"])}: {snippet}...')


# ---------------------------------------------------------------
# 1. Pure semantic search
# ---------------------------------------------------------------
query = 'teaching machines to recognize objects in pictures'
print(f'=== 1. Semantic search: "{query}"')
print_results(search(query))

# ---------------------------------------------------------------
# 2. Search with metadata filters
# ---------------------------------------------------------------
query = 'reinforcement learning'
filter_a = {'year': {'$gte': LATEST_YEAR - 4}, 'category': 'cs.LG'}
filter_b = {'year': {'$lt': 2015}}

print(f'\n=== 2A. "{query}", cs.LG, {LATEST_YEAR - 4}-{LATEST_YEAR}')
results_a = search(query, filter=filter_a)
print_results(results_a)

print(f'\n=== 2B. "{query}", year < 2015, any category')
results_b = search(query, filter=filter_b)
print_results(results_b)

print('\nComparison of A and B:')
print(f'  shared papers: {len({r["arxiv_id"] for r in results_a} & {r["arxiv_id"] for r in results_b})}')
print(f'  A categories: {sorted({r["category"] for r in results_a})}, years: {sorted({int(r["year"]) for r in results_a})}')
print(f'  B categories: {sorted({r["category"] for r in results_b})}, years: {sorted({int(r["year"]) for r in results_b})}')
print(f'  mean score A: {np.mean([r["score"] for r in results_a]):.4f}, B: {np.mean([r["score"] for r in results_b]):.4f}')

# ---------------------------------------------------------------
# 3. Similarity metrics on the local embeddings
# ---------------------------------------------------------------
embeddings = np.load('embeddings/embeddings.npy')
query = 'teaching machines to recognize objects in pictures'
q = encode_query(query)

print(f'\n=== 3. Metrics on local embeddings: "{query}"')
print(f'Norms: query {np.linalg.norm(q):.4f}, documents min {np.linalg.norm(embeddings, axis=1).min():.4f} '
      f'max {np.linalg.norm(embeddings, axis=1).max():.4f}')


def top_indices(scores: np.ndarray, largest: bool = True) -> list[int]:
  order = np.argsort(-scores if largest else scores)

  return order[:TOP_K].tolist()


def cosine_scores(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
  return (matrix @ vector) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector))


def print_top(name: str, indices: list[int], scores: np.ndarray) -> None:
  print(f'{name}:')

  for rank, i in enumerate(indices, start=1):
    print(f'  {rank}. [{scores[i]:.4f}] {df.loc[i, "title"]}')


metrics = {
  'cosine': (cosine_scores(embeddings, q), True),
  'dot product': (embeddings @ q, True),
  'L2 distance': (np.linalg.norm(embeddings - q, axis=1), False),
}
tops = {}

for name, (scores, largest) in metrics.items():
  tops[name] = top_indices(scores, largest)
  print_top(name, tops[name], scores)

print(f'\ncosine == dot product (same order): {tops["cosine"] == tops["dot product"]}')
print(f'cosine == L2 (same order): {tops["cosine"] == tops["L2 distance"]}')
print(f'cosine vs L2 shared in top-{TOP_K}: {len(set(tops["cosine"]) & set(tops["L2 distance"]))}')

l2 = metrics['L2 distance'][0]
cosine = metrics['cosine'][0]
print(f'max |L2^2 - (2 - 2*cos)| over all papers: {np.abs(l2 ** 2 - (2 - 2 * cosine)).max():.2e}')

# What if the embeddings were not normalised? Give every document a random length.
rng = np.random.default_rng(0)
scaled = embeddings * rng.uniform(0.5, 3.0, size=(len(embeddings), 1))
scaled_tops = {
  'cosine': top_indices(cosine_scores(scaled, q)),
  'dot product': top_indices(scaled @ q),
  'L2 distance': top_indices(np.linalg.norm(scaled - q, axis=1), largest=False),
}

print('\nSame embeddings with random lengths (not normalised):')
print(f'  cosine top-{TOP_K} unchanged: {scaled_tops["cosine"] == tops["cosine"]}')
print(f'  dot product top-{TOP_K} unchanged: {scaled_tops["dot product"] == tops["dot product"]}, '
      f'shared with cosine: {len(set(scaled_tops["dot product"]) & set(tops["cosine"]))}')
print(f'  L2 top-{TOP_K} unchanged: {scaled_tops["L2 distance"] == tops["L2 distance"]}, '
      f'shared with cosine: {len(set(scaled_tops["L2 distance"]) & set(tops["cosine"]))}')
