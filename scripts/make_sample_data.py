"""Generate the small synthetic dataset in examples/ (invented songs and listeners).

It includes a few deliberate data problems so the onboarding report has
something to explain: a duplicate id, an invalid id, out-of-range values and
songs without tags.
"""
import csv
import random
from pathlib import Path

random.seed(7)
OUT = Path('examples')
OUT.mkdir(exist_ok=True)
WORDS = ['Neon', 'River', 'Midnight', 'Paper', 'Golden', 'Silent', 'Electric', 'Velvet', 'Northern', 'Glass', 'Wild', 'Lonely',
         'Summer', 'Static', 'Hollow', 'Crimson', 'Ocean', 'Falling', 'Satellite', 'Echo', 'Morning', 'Ghost', 'Honey', 'Thunder']
NOUNS = ['Hearts', 'Lights', 'Road', 'Dreams', 'Fire', 'Waves', 'City', 'Rain', 'Skies', 'Lines', 'Stars', 'Machines', 'Bloom']
CLUSTERS = {
    'indie': (['indie', 'indie_rock', 'alternative'], 'rock', (.55, .6, .25, .5)),
    'chill': (['chillout', 'downtempo', 'ambient', 'mellow'], 'electronic', (.45, .3, .5, .4)),
    'metal': (['metal', 'heavy_metal', 'hard_rock'], 'metal', (.4, .92, .02, .3)),
    'pop': (['pop', 'dance', 'female_vocalists'], 'pop', (.75, .75, .15, .75)),
    'folk': (['folk', 'acoustic', 'singer_songwriter'], 'folk', (.45, .3, .85, .45)),
    'jazz': (['jazz', 'lounge', 'piano'], 'jazz', (.5, .3, .7, .55)),
}
artists = [(f'The {random.choice(WORDS)} {random.choice(NOUNS)}', cluster) for cluster in CLUSTERS for _ in range(6)]
songs = []
for i in range(300):
    artist, cluster = random.choice(artists)
    tags, genre, (d, e, a, v) = CLUSTERS[cluster]
    jitter = lambda x: round(min(1, max(0, random.gauss(x, .12))), 3)
    songs.append({'track_id': f'SAMPLE{i:04d}', 'name': f'{random.choice(WORDS)} {random.choice(NOUNS)}', 'artist': artist,
                  'tags': ', '.join(random.sample(tags, k=random.randint(1, len(tags)))), 'genre': genre,
                  'duration_ms': random.randint(150_000, 320_000), 'danceability': jitter(d), 'energy': jitter(e),
                  'acousticness': jitter(a), 'valence': jitter(v), 'tempo': random.randint(70, 170), 'loudness': round(random.uniform(-14, -3), 1)})
songs[10]['tags'] = ''; songs[10]['genre'] = ''          # no tags or genre
songs[20]['energy'] = 1.7                                  # out of range
songs[30]['tempo'] = 999                                   # out of range
songs.append(dict(songs[5]))                               # duplicate id
songs.append({**songs[6], 'track_id': 'bad id!'})          # invalid id
with (OUT / 'sample_catalog.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(songs[0])); writer.writeheader(); writer.writerows(songs)
by_cluster = {}
for song in songs[:300]:
    by_cluster.setdefault(next(c for a, c in artists if a == song['artist']), []).append(song['track_id'])
rows = []
for u in range(1500):
    favourites = random.sample(list(CLUSTERS), k=random.choice([1, 1, 2]))
    for _ in range(random.randint(4, 18)):
        cluster = random.choice(favourites) if random.random() < .85 else random.choice(list(CLUSTERS))
        rows.append({'user_id': f'listener{u}', 'track_id': random.choice(by_cluster[cluster]), 'plays': random.randint(1, 12)})
rows.append({'user_id': 'listener1', 'track_id': 'NOT_IN_CATALOGUE', 'plays': 3})
with (OUT / 'sample_interactions.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['user_id', 'track_id', 'plays']); writer.writeheader(); writer.writerows(rows)
print(f'{len(songs)} catalogue rows, {len(rows)} interaction rows')
