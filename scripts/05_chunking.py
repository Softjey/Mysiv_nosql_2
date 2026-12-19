import os
import re
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, models

load_dotenv()

MODEL_NAME = 'allenai/specter2_base'
VECTOR_DIM = 768
PAPERS_COUNT = 30
CHUNK_WORDS = 60
OVERLAP_WORDS = 15
BATCH_SIZE = 100
TOP_K = 5
STRATEGIES = {'fixed': 'arxiv-chunks-fixed', 'semantic': 'arxiv-chunks-semantic'}
QUERIES = [
  'deep learning for image classification',
  'quantum entanglement in many-body systems',
  'galaxy formation and dark matter',
]

pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])

transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode='cls')
model = SentenceTransformer(modules=[transformer, pooling])

df = pd.read_parquet('data/arxiv_subset.parquet')


def fixed_chunks(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
  words = text.split()
  step = size - overlap
  chunks = []

  for start in range(0, len(words), step):
    chunks.append(' '.join(words[start:start + size]))

    if start + size >= len(words):
      break

  return chunks


def split_sentences(text: str) -> list[str]:
  # a sentence ends with . ! ? followed by a space and a capital letter or a LaTeX/math opener
  return re.split(r'(?<=[.!?])\s+(?=[A-Z$\\(])', text.strip())


def semantic_chunks(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
  chunks: list[str] = []
  current: list[str] = []
  current_words = 0

  for sentence in split_sentences(text):
    sentence_words = len(sentence.split())

    if current and current_words + sentence_words > max_words:
      chunks.append(' '.join(current))
      current, current_words = [], 0

    current.append(sentence)
    current_words += sentence_words

  if current:
    chunks.append(' '.join(current))

  return chunks


def is_cut(chunk: str) -> bool:
  # a chunk is cut when it does not end with sentence punctuation or does not start with a capital
  return not re.search(r'[.!?]["\')\]$]*$', chunk) or not re.match(r'[A-Z$\\(]', chunk)


# ---------------------------------------------------------------
# 1. The 30 papers with the longest abstracts
# ---------------------------------------------------------------
papers = df.assign(words=df['abstract'].str.split().str.len()).nlargest(PAPERS_COUNT, 'words').reset_index(drop=True)
print(f'Papers: {len(papers)}, abstract length {papers["words"].min()}-{papers["words"].max()} words')

# ---------------------------------------------------------------
# 2. Chunking with both strategies
# ---------------------------------------------------------------
chunkers = {'fixed': fixed_chunks, 'semantic': semantic_chunks}
records: dict[str, list[dict]] = {name: [] for name in STRATEGIES}

for _, paper in papers.iterrows():
  for name, chunker in chunkers.items():
    for number, text in enumerate(chunker(paper['abstract'])):
      records[name].append({
        'id': f'{paper["id"]}_{name}_{number}',
        'text': text,
        'metadata': {
          'arxiv_id': paper['id'],
          'title': paper['title'],
          'text': text,
          'chunk_no': number,
          'year': int(paper['year']),
          'category': paper['category'],
        },
      })

print('\nStrategy comparison:')

for name, rows in records.items():
  sizes = [len(r['text'].split()) for r in rows]
  cut = sum(is_cut(r['text']) for r in rows)
  print(f'  {name:9s} chunks: {len(rows)}, words per chunk min/mean/max: {min(sizes)}/{np.mean(sizes):.0f}/{max(sizes)}, '
        f'cut mid-sentence: {cut} ({cut / len(rows):.0%})')

print('\nEffect of the overlap on the fixed strategy (chunk size 60 words):')

for overlap in (0, 10, 15, 30):
  chunks = [c for text in papers['abstract'] for c in fixed_chunks(text, CHUNK_WORDS, overlap)]
  total_words = sum(len(c.split()) for c in chunks)
  source_words = int(papers['words'].sum())
  print(f'  overlap {overlap:2d}: {len(chunks)} chunks, {total_words} words stored for {source_words} source words '
        f'({total_words / source_words:.2f}x)')

# ---------------------------------------------------------------
# 3-5. Indexes, embeddings, batch upload
# ---------------------------------------------------------------
indexes = {}

for name, index_name in STRATEGIES.items():
  if index_name not in pc.list_indexes().names():
    pc.create_index(
      name=index_name,
      dimension=VECTOR_DIM,
      metric='cosine',
      spec=ServerlessSpec(cloud='aws', region='us-east-1'),
    )

  while not pc.describe_index(index_name).status['ready']:
    time.sleep(1)

  indexes[name] = pc.Index(index_name)
  rows = records[name]
  embeddings = model.encode(
    [r['text'] for r in rows],
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
  )

  for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f'Uploading {name}'):
    indexes[name].upsert(vectors=[
      {'id': r['id'], 'values': embeddings[start + i].astype(float).tolist(), 'metadata': r['metadata']}
      for i, r in enumerate(rows[start:start + BATCH_SIZE])
    ])

  for _ in range(60):
    total = indexes[name].describe_index_stats()['total_vector_count']

    if total >= len(rows):
      break

    time.sleep(1)

  print(f'{index_name}: {total} vectors')


# ---------------------------------------------------------------
# 6. Search over chunks
# ---------------------------------------------------------------
def search_chunks(name: str, query: str, top_k: int = TOP_K) -> list[dict]:
  vector = model.encode(query, normalize_embeddings=True).astype(float).tolist()
  response = indexes[name].query(vector=vector, top_k=top_k, include_metadata=True)

  return [{'score': m['score'], **m['metadata']} for m in response['matches']]


for query in QUERIES:
  print(f'\n=== "{query}"')

  for name in STRATEGIES:
    print(f'--- {name}')

    for rank, hit in enumerate(search_chunks(name, query), start=1):
      print(f'{rank}. [{hit["score"]:.4f}] {hit["title"][:70]} (chunk {int(hit["chunk_no"])})')
      print(f'   {hit["text"][:140]}...')
