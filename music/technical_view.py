"""Optional technical demonstration outside the customer listening screen."""
import html
import json
import os
from collections import Counter
from pathlib import Path

import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network


@st.cache_resource(show_spinner=False)
def graph_service(uri, user, password):
    from music.graph import MusicGraph
    return MusicGraph(uri=uri, user=user, password=password)

def render(catalog, ROOT, seeds):
    view = st.radio('Technical demonstration', ['Explore Connections', 'Data and Results'], horizontal=True)
    if view == 'Explore Connections':
        st.write('Songs connect to artists, tags, genres, and listeners. A line shows a stored relationship, not proof that you will like a song.')
        if st.button('Show connections', disabled=not seeds):
            graph = None
            try:
                graph = graph_service(os.getenv('NEO4J_URI', 'bolt://localhost:7687'), os.getenv('NEO4J_USER', 'neo4j'), os.environ['NEO4J_PASSWORD'])
                fingerprint = catalog.db.execute("SELECT value FROM metadata WHERE key='training_fingerprint'").fetchone()
                if not fingerprint or not graph.matches_training(fingerprint[0]):
                    raise ValueError('Import the matching training graph before exploring connections.')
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

    if view == 'Data and Results':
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
        for name in ['processing', 'graph_import', 'evaluation', 'benchmark', 'upgraded_evaluation']:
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
        upgraded_path = ROOT / 'upgraded_evaluation.json'
        if not upgraded_path.exists():
            upgraded_path = Path(__file__).resolve().parents[1] / 'results' / 'upgraded_evaluation.json'
        if upgraded_path.exists():
            upgraded = json.loads(upgraded_path.read_text(encoding='utf-8'))
            comparison = pd.DataFrame.from_dict(upgraded['methods'], orient='index').reset_index(names='Method')
            st.plotly_chart(px.bar(comparison, x='Method', y=['recall_at_10', 'ndcg_at_10'], barmode='group', title='Upgraded comparison on the same hidden songs'), use_container_width=True)
            st.caption(f"Saved project study: {upgraded['test_users']} sampled test users, up to five training seeds each. This is a different protocol from the historical study above; it is not a live evaluation of your session or a replacement catalog.")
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
