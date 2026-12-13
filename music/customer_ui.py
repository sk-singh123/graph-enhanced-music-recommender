"""Small presentation helpers; ranking remains in the recommendation engine."""
from collections import Counter
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

live_search = components.declare_component('song_search', path=str(Path(__file__).parent/'live_search'))


def search_choices(songs):
    counts = Counter((s['name'], s['artist']) for s in songs)
    versions = Counter()
    choices = []
    for song in songs:
        identity = song['name'], song['artist']
        versions[identity] += 1
        choices.append({'id': song['track_id'], 'name': song['name'], 'artist': song['artist'],
                        'version': f'Recording {versions[identity]}' if counts[identity] > 1 else ''})
    return choices


def search(engine):
    state = st.session_state
    for key, value in [('search_title',''),('search_artist',''),('selected_song',None),('search_event',None)]:
        if key not in state: state[key] = value
    title, artist = state.search_title, state.search_artist
    matches, approximate = engine.search(title.strip(), artist.strip(), limit=8) if title.strip() or artist.strip() else ([],False)
    message = 'Choose a song below.' if matches else 'No matches yet. Try fewer words or clear the artist.' if title.strip() or artist.strip() else 'Suggestions appear as you type. Choose a song to begin.'
    if approximate and matches: message = 'Did you mean one of these?'
    value = live_search(title=title, artist=artist, matches=search_choices(matches), selected=state.selected_song,
                        message=message, key='live_song_search', default=None)
    if value and value.get('event') != state.search_event:
        state.search_event = value.get('event')
        state.search_title = str(value.get('title',''))[:160]
        state.search_artist = str(value.get('artist',''))[:160]
        state.selected_song = None
        if value.get('action') == 'select' and value.get('title') == title and value.get('artist') == artist:
            if value.get('selected') in {song['track_id'] for song in matches}:
                state.selected_song = value['selected']
        st.rerun()
    return state.selected_song


def reason(result):
    signals = result.get('signals', {})
    if signals.get('listening', 0) > 0:
        return 'Connected by listeners who played similar songs.'
    if signals.get('content', 0) > 0:
        return 'Shares musical features or tags with your starting songs.'
    if signals.get('graph', 0) > 0:
        return 'Connected to your choices through other songs, artists or tags.'
    return 'A suggestion based on the available song information.'
