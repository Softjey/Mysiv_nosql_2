import json
import os
import random

import pandas as pd
from tqdm import tqdm

INPUT_FILE = 'arxiv-metadata-oai-snapshot.json'
OUTPUT_FILE = 'data/arxiv_subset.parquet'
MAX_RECORDS = 10_000
SEED = 42

os.makedirs('data', exist_ok=True)


def extract_year(paper: dict) -> int:
  # year of the first version = publication date; update_date can be years later
  try:
    versions = paper.get('versions', [])

    if versions:
      # "Mon, 2 Apr 2007 19:18:42 GMT" -> 2007
      return int(versions[0]['created'].split()[3])
  except (IndexError, ValueError, KeyError):
    pass

  return int(paper.get('update_date', '2000-01-01')[:4])


def format_authors(paper: dict) -> str:
  parsed = paper.get('authors_parsed', [])

  if parsed:
    parts = []

    for entry in parsed[:10]:
      last = entry[0].strip() if len(entry) > 0 else ''
      first = entry[1].strip() if len(entry) > 1 else ''

      if last:
        parts.append(f'{last} {first}'.strip())

    return ', '.join(parts)

  return ' '.join(paper.get('authors', '').split())


def clean(text: str) -> str:
  return ' '.join(text.split())


# The file is ordered by submission date, so its first 10 000 lines would all come from one month (April 2007)
# and the year/category filters in 04_search.py would be meaningless. Reservoir sampling with a fixed seed
# gives a uniform random subset of the whole file in one pass.
rng = random.Random(SEED)
reservoir: list[str] = []
seen = 0

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
  for line in tqdm(f, desc='Reading dataset'):
    if not line.strip():
      continue

    seen += 1

    if len(reservoir) < MAX_RECORDS:
      reservoir.append(line)
    else:
      slot = rng.randrange(seen)

      if slot < MAX_RECORDS:
        reservoir[slot] = line

records = []

for line in reservoir:
  paper = json.loads(line)
  abstract = clean(paper.get('abstract') or '')
  title = clean(paper.get('title') or '')

  # skip papers without an abstract or a title
  if not abstract or not title:
    continue

  # "cs.LG cs.AI" -> primary category is the first one
  primary_category = (paper.get('categories') or 'unknown').split()[0]

  records.append({
    'id': paper['id'],
    'title': title,
    'abstract': abstract,
    'authors': format_authors(paper),
    'year': extract_year(paper),
    'category': primary_category,
  })

df = pd.DataFrame(records).sort_values('id').reset_index(drop=True)

print(f'\nLines in the source file: {seen}')
print(f'Papers loaded: {len(df)}')
print('\nTop-10 categories:')
print(df['category'].value_counts().head(10))
print('\nPapers per year (last 10 years):')
print(df['year'].value_counts().sort_index().tail(10))
print('\nSample record:')
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f'\nSaved to {OUTPUT_FILE}')
