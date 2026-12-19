import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = 'data/arxiv_subset.parquet'
INPUT_EMBEDDINGS = 'embeddings/embeddings.npy'
INDEX_NAME = 'arxiv-papers'
VECTOR_DIM = 768
BATCH_SIZE = 100  # 200 vectors of 768 floats exceed the 2 MB request limit of the REST API

pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])

if INDEX_NAME not in pc.list_indexes().names():
  # embeddings are normalised, so cosine, dot product and L2 give the same ranking; cosine is the safe default
  pc.create_index(
    name=INDEX_NAME,
    dimension=VECTOR_DIM,
    metric='cosine',
    spec=ServerlessSpec(cloud='aws', region='us-east-1'),
  )
  print(f'Index {INDEX_NAME} created')
else:
  print(f'Index {INDEX_NAME} already exists')

while not pc.describe_index(INDEX_NAME).status['ready']:
  time.sleep(1)

index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

assert len(df) == len(embeddings), 'parquet and embeddings are out of sync, rerun 02_embed.py'
assert embeddings.shape[1] == VECTOR_DIM, f'expected {VECTOR_DIM} dimensions, got {embeddings.shape[1]}'

# Pinecone limits metadata to 40 KB per vector, so long text is truncated;
# the full abstract stays in the parquet file and is looked up by arxiv_id after a search
for start in tqdm(range(0, len(df), BATCH_SIZE), desc='Uploading'):
  batch = df.iloc[start:start + BATCH_SIZE]
  vectors = [
    {
      'id': f'paper_{start + offset}',
      'values': embeddings[start + offset].astype(float).tolist(),
      'metadata': {
        'arxiv_id': row['id'],
        'title': row['title'],
        'abstract': row['abstract'][:500],
        'authors': row['authors'][:200],
        'year': int(row['year']),
        'category': row['category'],
      },
    }
    for offset, (_, row) in enumerate(batch.iterrows())
  ]
  index.upsert(vectors=vectors)

# the index is eventually consistent: wait until the count catches up
for _ in range(60):
  total = index.describe_index_stats()['total_vector_count']

  if total >= len(df):
    break

  time.sleep(1)

print(f'Vectors in the index: {total}')
