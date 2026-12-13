"""Mixed read traffic for the API.

    MUSIC_RATE_LIMIT=100000/minute MUSIC_RECOMMEND_RATE_LIMIT=100000/minute uvicorn music.api.app:create_app --factory &
    locust -f loadtest/locustfile.py --headless -u 20 -r 5 -t 60s --host http://127.0.0.1:8000 --json
"""
import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

SEEDS = json.loads(Path(os.environ.get('LOAD_SEEDS', 'loadtest/seeds.json')).read_text())
QUERIES = ['love', 'story', 'hello', 'night', 'dance', 'rain', 'Love Stroy', 'beatles', 'heart', 'summer']


class Listener(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(6)
    def hybrid(self):
        self.client.post('/v1/recommendations', json={'seeds': random.sample(SEEDS, random.choice([1, 3, 5])), 'count': 10},
                         name='POST /v1/recommendations [hybrid]')

    @task(1)
    def colisten(self):
        self.client.post('/v1/recommendations', json={'seeds': random.sample(SEEDS, 3), 'strategy': 'colisten'},
                         name='POST /v1/recommendations [colisten]')

    @task(2)
    def search(self):
        self.client.get('/v1/search', params={'q': random.choice(QUERIES)}, name='GET /v1/search')

    @task(1)
    def song(self):
        self.client.get(f'/v1/songs/{random.choice(SEEDS)}', name='GET /v1/songs/{id}')
