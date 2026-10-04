"""A simple search page backed by saved results, not the raw listening table."""
import html
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from music.store import Catalog
from music.scoring import recommend
from music.media import spotify_link, preview_available

st.set_page_config(page_title='Spotify Song Recommender', layout='centered')
ROOT = Path(os.getenv('ARTIFACTS_DIR', 'artifacts'))
st.title('Welcome to the Spotify Song Recommender!')
st.write('Enter a song and its artist. Choose a match, then find songs to try next.')
if not (ROOT / 'catalog.sqlite').exists():
    st.info('Your music catalog is not ready yet. Download the two CSV files from Kaggle, then follow the preparation steps in the README. Come back here when preparation finishes.')
    st.stop()
if (ROOT / 'catalog_mode.json').exists():
    mode = json.loads((ROOT / 'catalog_mode.json').read_text())
    if mode.get('mode') == 'content_only':
        st.info('Content-only catalog: these suggestions use audio features and tags. Run the full preparation steps to add listening-history and graph evidence.')


@st.cache_data(ttl=3600, show_spinner=False)
def check_preview(url):
    return preview_available(url)


def show_song(song, position=None):
    if position is None:
        st.write(f"**{song['name']}** by {song['artist']}")
    else:
        st.subheader(f"{position}. {song['name']} by {song['artist']}")
    url = song.get('spotify_preview_url')
    if check_preview(url):
        st.audio(url, format='audio/mp3')
        st.caption('If the player cannot start, try the Spotify link. Availability can change.')
    else:
        st.caption('Preview unavailable')
    link = spotify_link(song.get('spotify_id'))
    if link: st.link_button('Open in Spotify', link)


try:
    catalog = Catalog(ROOT / 'catalog.sqlite')
except Exception:
    logging.exception('Could not open serving database')
    st.error('The catalog could not be opened. Run the catalog-building step in the README again, then refresh this page.')
    st.stop()

title = st.text_input('Enter a song name:', key='song_name')
artist = st.text_input('Enter the artist name:', key='artist_name')
matches = catalog.search(title.strip(), artist.strip()) if title.strip() or artist.strip() else []
if (title or artist) and not matches:
    st.info('No matching songs yet. Try a shorter part of the title, or clear the artist field.')
if len(matches) == 40:
    st.caption('Showing the first 40 matches. Add more of the title or artist to narrow the search.')
selected = st.selectbox('Choose the matching song', [song['track_id'] for song in matches],
    format_func=lambda key: next(f"{s['name']} — {s['artist']} ({key[-6:]})" for s in matches if s['track_id'] == key), index=None)
multi = st.checkbox('Use more than one song')
if 'basket' not in st.session_state: st.session_state.basket = []
if multi:
    if st.button('Add selected song', disabled=selected is None):
        if selected not in st.session_state.basket:
            if len(st.session_state.basket) < 5: st.session_state.basket.append(selected)
            else: st.warning('You have five songs already. Remove one before adding another.')
    st.session_state.basket = st.multiselect('Your starting songs (up to five)', st.session_state.basket,
        default=st.session_state.basket, format_func=lambda key: f"{catalog.song(key)['name']} — {catalog.song(key)['artist']}")
seeds = st.session_state.basket if multi else ([selected] if selected else [])
count = st.selectbox('How many recommendations do you want?', [5, 10, 15, 20], index=1)
balance = st.slider('Recommendation balance: shared listeners → similar sound', 0, 100, 50)/100
st.caption(f'Similar sound and tags: {balance*80:.0f}% · Shared listeners: {(1-balance)*80:.0f}% · Graph relationships: 20%. Missing signals share their weight among the available signals.')
tabs = st.tabs(['Recommendations', 'Explore Connections', 'Data and Results'])
with tabs[0]:
    if st.button('Get Recommendations', type='primary', disabled=not seeds):
        graph = None
        try:
            if os.getenv('NEO4J_PASSWORD'):
                from music.graph import MusicGraph
                graph = MusicGraph()
                graph.driver.verify_connectivity()
                fingerprint = catalog.db.execute("SELECT value FROM metadata WHERE key='training_fingerprint'").fetchone()
                if not fingerprint or not graph.matches_training(fingerprint[0]):
                    raise ValueError('The graph import does not match the current catalog.')
        except Exception:
            if graph: graph.close()
            graph = None
        started = time.perf_counter()
        with st.spinner('Finding songs that connect with your choices…'):
            try:
                try:
                    results = recommend(catalog, seeds, count, balance, graph)
                except Exception:
                    if graph is None: raise
                    logging.exception('Graph query failed; using available signals')
                    graph.close()
                    graph = None
                    results = recommend(catalog, seeds, count, balance)
                st.session_state.results = results
                st.session_state.result_seeds = list(seeds)
                st.session_state.graph_used = graph is not None
                st.session_state.requested_count = count
                st.session_state.latency = time.perf_counter()-started
            except Exception:
                logging.exception('Recommendation request failed')
                st.error('We could not build this list. Try selecting the songs again. If this continues, rebuild the saved catalog using the README.')
            finally:
                if graph: graph.close()
    if 'results' in st.session_state:
        st.subheader('Your selected songs')
        for seed in st.session_state.result_seeds: show_song(catalog.song(seed))
        if not st.session_state.graph_used:
            st.info('Graph relationships are unavailable. This list uses the other available signals. Start Neo4j and import the graph to include relationships.')
        st.subheader('Songs to try next')
        if len(st.session_state.results) < st.session_state.requested_count:
            st.info('There are fewer supported matches than requested. Try a different starting song to explore more of the catalog.')
        for index, result in enumerate(st.session_state.results, 1):
            show_song(result['song'], index)
            st.write(result['explanation'])
            with st.expander('How this song was scored'):
                names = {'content':'Sound and tags', 'listening':'Shared listeners', 'graph':'Graph relationships'}
                st.table({'Evidence':[names.get(key,key) for key in result['signals']],
                          'Score':[f'{score:.3f}' if score is not None else 'Unavailable' for score in result['signals'].values()]})
                st.caption('Scores run from 0 to 1. A larger value means stronger evidence, not a probability that you will like the song.')
            st.divider()
        st.caption(f"Recommendations took {st.session_state.latency:.2f} seconds, excluding preview checks. Results stay here until you request a new list.")

with tabs[1]:
    st.write('Songs connect to artists, tags, genres, and listeners. A line shows a stored relationship, not proof that you will like a song.')
    if st.button('Show connections', disabled=not seeds):
        graph = None
        try:
            from music.graph import MusicGraph
            graph = MusicGraph()
            rows = graph.neighborhood(seeds[0])
            network = Network(height='450px', width='100%', bgcolor='white', cdn_resources='in_line')
            colors = {'Song': '#3b82f6', 'Artist': '#a855f7', 'Tag': '#eab308', 'Genre': '#16a34a', 'User': '#f97316'}
            network.add_node('Song:'+seeds[0], label=catalog.song(seeds[0])['name'], color=colors['Song'])
            for row in rows:
                target = row['kind']+':'+row['target']
                label = 'Listener '+row['target'][:6] if row['kind'] == 'User' else row['name']
                network.add_node(target, label=label, title=html.escape(row['kind']+': '+label), color=colors.get(row['kind'], '#777777'))
                relationship_names = {'LISTENED_TO':'Listened to', 'PERFORMED_BY':'Performed by', 'HAS_TAG':'Tagged as', 'HAS_GENRE':'Genre'}
                network.add_edge('Song:'+seeds[0], target, title=relationship_names.get(row['relationship'], 'Connected to'))
            components.html(network.generate_html(), height=470)
            st.caption('Blue: songs · Purple: artists · Yellow: tags · Green: genres · Orange: listeners. Drag nodes or hover for details. At most 40 nodes are shown.')
        except Exception:
            st.info('Connections are not ready. Start Neo4j and run the graph import described in the README, then try again.')
        finally:
            if graph: graph.close()

with tabs[2]:
    report = ROOT / 'inspection.json'
    if report.exists():
        data = json.loads(report.read_text(encoding='utf-8'))
        st.subheader('Measured source data')
        users = data['history']['unique_ids'].get('history:user_id',0)
        st.write(f"Song rows: {data['songs']['rows']:,} · Listeners: {users:,} · Listening records: {data['history']['rows']:,}")
        st.json(data)
    else:
        st.info('Run the inspection command to measure the source files. No dataset counts are assumed.')
    import pandas as pd
    popular = pd.read_sql_query('SELECT s.name,s.artist,p.listeners,p.total_plays FROM popularity p JOIN songs s ON s.id=p.id ORDER BY p.total_plays DESC LIMIT 15', catalog.db)
    if not popular.empty:
        st.plotly_chart(px.bar(popular, x='name', y='total_plays', title='Most-played songs in training records', labels={'name':'Song','total_plays':'Total plays'}), use_container_width=True)
        artists = pd.read_sql_query('SELECT s.artist,sum(p.total_plays) AS plays FROM popularity p JOIN songs s ON s.id=p.id GROUP BY s.artist ORDER BY plays DESC LIMIT 15', catalog.db)
        st.plotly_chart(px.bar(artists, x='artist', y='plays', title='Most-played artists in training records'), use_container_width=True)
    tags, genres = Counter(), Counter()
    for song in catalog.songs():
        tags.update(song['tags']); genres.update(song['genres'])
    for label, counts in [('Tags', tags), ('Genres', genres)]:
        if counts:
            st.plotly_chart(px.bar(x=list(dict(counts.most_common(15))), y=list(dict(counts.most_common(15)).values()), labels={'x': label, 'y':'Songs'}, title=f'Most common {label.lower()}'), use_container_width=True)
    st.caption('A tag is a listener label, such as “happy”; a genre is a separate field. Missing labels are omitted. Plays count repeated listening; records count user–song pairs.')
    for name, x, y, title_text in [('activity','songs_per_user','users','Training songs per listener'), ('play_distribution','log2_plays','count','Play-count distribution (powers of two)')]:
        if (ROOT / name).exists():
            frame = pd.read_parquet(ROOT / name)
            if name == 'play_distribution':
                frame = frame.sort_values('log2_plays')
                frame['Play range'] = frame.log2_plays.map(lambda exponent: f'{2**int(exponent):,} to under {2**(int(exponent)+1):,}')
                x = 'Play range'
                title_text = 'How often a listener played a song'
            st.plotly_chart(px.bar(frame, x=x, y=y, title=title_text,
                labels={'count':'User–song records', 'users':'Listeners', 'songs_per_user':'Different songs per listener'}), use_container_width=True)
    for name in ['processing', 'graph_import', 'evaluation', 'benchmark']:
        path = ROOT / f'{name}.json'
        if path.exists():
            with st.expander(name.replace('_',' ').title()): st.json(json.loads(path.read_text(encoding='utf-8')))
        else: st.caption(f'{name.replace("_", " ").capitalize()}: no measured output yet.')
    if (ROOT / 'evaluation.json').exists():
        measured = json.loads((ROOT / 'evaluation.json').read_text())
        if measured.get('evaluated_users', 0):
            comparison = pd.DataFrame.from_dict(measured['methods'], orient='index').reset_index(names='Method')
            st.plotly_chart(px.bar(comparison, x='Method', y=['recall_at_10','ndcg_at_10'], barmode='group', title='Held-out recommendation quality'), use_container_width=True)
            st.caption(f"Measured on {measured['evaluated_users']} eligible users. Missing methods were not evaluated.")
    if (ROOT / 'benchmark.json').exists():
        measured = json.loads((ROOT / 'benchmark.json').read_text())
        if measured.get('runs'):
            timing = pd.DataFrame(measured['runs'])
            st.plotly_chart(px.line(timing, x='fraction', y='seconds', markers=True, labels={'fraction':'Share of interactions','seconds':'Processing seconds'}, title='Measured local processing time'), use_container_width=True)
            if 'graph_import_seconds' in timing and timing.graph_import_seconds.notna().any():
                st.plotly_chart(px.line(timing, x='fraction', y='graph_import_seconds', markers=True,
                    labels={'fraction':'Share of interactions','graph_import_seconds':'Import seconds'}, title='Fresh graph import time'), use_container_width=True)
            if 'full_hybrid_request_seconds' in timing:
                timing['Median request seconds'] = timing.full_hybrid_request_seconds.map(lambda values: pd.Series(values).median())
                st.plotly_chart(px.line(timing, x='fraction', y='Median request seconds', markers=True,
                    labels={'fraction':'Share of interactions'}, title='Full-hybrid recommendation time'), use_container_width=True)
            st.caption('These are local measurements on a shared machine. The full processing run is reused, and graph startup is excluded. Read the saved measurement notes before comparing timings.')
catalog.close()
