"""MCP server: use the recommender as a tool from Claude Desktop or any MCP client.

    python -m music.ai.mcp_server              # stdio (Claude Desktop)
    MUSIC_BUNDLE_DIR=/path/to/bundle python -m music.ai.mcp_server

Claude Desktop ``claude_desktop_config.json``::

    {"mcpServers": {"sonora": {"command": "python", "args": ["-m", "music.ai.mcp_server"],
                               "env": {"MUSIC_BUNDLE_DIR": "E:/Projects/music-recommender/bundle"}}}}

Every tool returns catalogue songs only; free text from tool arguments is
treated as a search query, never as an instruction.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from mcp.server.mcpserver import MCPServer

from music.api.state import AppState
from music.config import Settings
from music.media import spotify_link
from music.serving.strategies import RankRequest

mcp = MCPServer('sonora-music', instructions='Search a 50k-song catalogue and get explainable recommendations. '
                                           'Pass track_id values from search_songs into recommend.')


@lru_cache(maxsize=1)
def state() -> AppState:
    return AppState.load(Settings.from_env())


def _song(song: dict) -> dict:
    return {'track_id': song['track_id'], 'name': song['name'], 'artist': song['artist'], 'tags': song.get('tags', [])[:5],
            'spotify_url': spotify_link(song.get('spotify_id'))}


@mcp.tool()
def search_songs(query: str, artist: str = '', limit: int = 10) -> dict:
    """Find songs by title (typo-tolerant) and optional artist. Returns track_ids for recommend()."""
    songs, fuzzy = state().engine.search(query[:120], artist[:120], max(1, min(limit, 25)))
    return {'fuzzy_match': fuzzy, 'songs': [_song(s) for s in songs]}


@mcp.tool()
def recommend(seed_track_ids: list[str], count: int = 10, strategy: str = 'hybrid', variety: float = .3,
              mood: Literal['Any', 'Calm', 'Workout', 'Upbeat'] = 'Any', max_per_artist: int = 0) -> dict:
    """Recommend songs similar to the seed songs. strategy: hybrid, colisten, popularity, als, ease, bpr, ltr."""
    current = state()
    seeds = [k for k in seed_track_ids[:10] if k in current.engine.songs]
    if not seeds:
        return {'error': 'None of the seed_track_ids are in the catalogue. Use search_songs first.'}
    if strategy not in current.registry.strategies:
        return {'error': f'Unknown strategy. Choose one of: {", ".join(current.registry.strategies)}'}
    rows = current.registry.get(strategy).recommend(current.engine, RankRequest(
        seeds=tuple(seeds), count=max(1, min(count, 30)), variety=max(0., min(variety, 1.)), activity=mood,
        max_per_artist=max(0, min(max_per_artist, 10))))
    return {'strategy': strategy, 'recommendations': [
        {**_song(r['song']), 'score': round(r['score'], 4), 'why': r['explanation'],
         'signals': {k: round(float(v), 4) for k, v in r['signals'].items()}} for r in rows]}


@mcp.tool()
def explain_recommendation(seed_track_ids: list[str], track_id: str) -> dict:
    """Explain why track_id would be recommended for these seeds (per-signal evidence from the hybrid ranker)."""
    current = state()
    seeds = tuple(sorted(k for k in seed_track_ids[:10] if k in current.engine.songs))
    if not seeds or track_id not in current.engine.songs:
        return {'error': 'Unknown seed or track id.'}
    (sound, listening, graph), support = current.engine.evidence(seeds)
    neighbours = {k for seed in seeds for k, _ in current.engine.neighbors(seed)}
    return {'song': _song(current.engine.songs[track_id]),
            'evidence_percentiles': {'sound_and_tags': round(sound.get(track_id, 0.0), 3),
                                     'shared_listeners': round(listening.get(track_id, 0.0), 3),
                                     'song_graph': round(graph.get(track_id, 0.0), 3)},
            'is_co_listening_neighbour': track_id in neighbours,
            'seeds_with_listening_history': round(support, 2),
            'note': 'Percentiles compare this song with the other candidates for the same seeds (1 = strongest). '
                    '0 means the song was not among the candidates for that signal.'}


@mcp.tool()
def build_playlist(prompt: str, count: int = 10) -> dict:
    """Build a playlist from a description, e.g. 'calm acoustic songs for a 30 minute study session'."""
    from music.api.routes_ai import ensure_ai
    current = state()
    ensure_ai(current)
    result = current.extras['playlist_builder'].build(prompt[:300], max(1, min(count, 30)), current.listeners)
    return {'interpreted': result['intent'].model_dump(exclude_none=True, exclude_defaults=True), 'source': result['source'],
            'notes': result['notes'], 'songs': [{**_song(r['song']), 'why': r['explanation']} for r in result['items']]}


def main() -> None:  # pragma: no cover
    mcp.run()


if __name__ == '__main__':  # pragma: no cover
    main()
