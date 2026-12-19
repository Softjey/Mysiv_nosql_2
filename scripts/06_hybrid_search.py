import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = 'arxiv-papers'
MODEL_NAME = 'allenai/specter2_base'
TOP_K = 10  # fetch wider lists so that RRF has something to re-rank
SHOW = 5
RRF_K = 60
QUERIES = [
  'BERT fine-tuning',
  'Yann LeCun convolutional networks',
  'making computers understand human emotions from text',
]

pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])
index = pc.Index(INDEX_NAME)

transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode='cls')
model = SentenceTransformer(modules=[transformer, pooling])

df = pd.read_parquet('data/arxiv_subset.parquet').reset_index(drop=True)


def tokenize(text: str) -> list[str]:
  return re.findall(r'\w+', text.lower())


# authors are part of the BM25 text, otherwise a query with an author name could never match
bm25 = BM25Okapi([tokenize(f'{row.title} {row.authors} {row.abstract}') for row in df.itertuples()])


def bm25_search(query: str, top_k: int = TOP_K) -> list[int]:
  scores = bm25.get_scores(tokenize(query))

  return np.argsort(-scores)[:top_k].tolist()


def vector_search(query: str, top_k: int = TOP_K) -> list[int]:
  vector = model.encode(query, normalize_embeddings=True).astype(float).tolist()
  response = index.query(vector=vector, top_k=top_k)

  # ids look like "paper_<row number>"
  return [int(match['id'].split('_')[1]) for match in response['matches']]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
  # score(d) = sum over rankings of 1 / (k + rank), rank starts at 1
  scores: dict[int, float] = {}

  for ranking in rankings:
    for rank, doc in enumerate(ranking, start=1):
      scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)

  return scores


def hybrid_search(query: str, top_k: int = SHOW, k: int = RRF_K) -> list[tuple[int, float]]:
  scores = rrf([bm25_search(query), vector_search(query)], k)

  return sorted(scores.items(), key=lambda item: -item[1])[:top_k]


def show(label: str, docs: list[int], scores: list[float] | None = None) -> None:
  print(f'--- {label}')

  for rank, doc in enumerate(docs, start=1):
    extra = f'[{scores[rank - 1]:.4f}] ' if scores else ''
    print(f'{rank}. {extra}{df.loc[doc, "title"][:80]} ({df.loc[doc, "category"]}, {df.loc[doc, "year"]})')


for query in QUERIES:
  print(f'\n=== "{query}"')
  bm25_docs = bm25_search(query)[:SHOW]
  vector_docs = vector_search(query)[:SHOW]
  hybrid = hybrid_search(query)

  show('BM25', bm25_docs)
  show('Vector', vector_docs)
  show('Hybrid (RRF, k=60)', [d for d, _ in hybrid], [s for _, s in hybrid])

  only_hybrid = [d for d, _ in hybrid if d not in bm25_docs and d not in vector_docs]
  print(f'In hybrid top-{SHOW} but in neither top-{SHOW}: {only_hybrid}')

  for k in (1, 60):
    print(f'k={k:2d}: {[d for d, _ in hybrid_search(query, k=k)]}')
