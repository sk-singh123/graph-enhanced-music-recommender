"""Customer listening experience, with an optional product and technical demo."""
import html
import json
import logging
import os
from pathlib import Path

import streamlit as st

from music import customer_ui
from music.engine import get_engine, playlist_csv
from music.media import preview_url, spotify_link
from music.store import Catalog

st.set_page_config(page_title='Sonora | Find your next favourite', page_icon='🎵', layout='centered')
ROOT = Path(os.getenv('ARTIFACTS_DIR', 'artifacts'))
PROJECT = Path(__file__).resolve().parent
st.markdown('''<style>
.block-container{max-width:930px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:#f7f8fc}
h1,h2,h3{color:#18243a;letter-spacing:-.025em}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:18px}
.stButton button,.stDownloadButton button,.stLinkButton a{border-radius:11px}
.hero{background:linear-gradient(115deg,#141c35,#342653);border-radius:22px;padding:34px 36px;color:#fff;margin:12px 0 26px}
.hero .brand{color:#79dfcd;letter-spacing:.18em;font-size:12px;font-weight:700}
.hero h1{color:white;font-size:38px;line-height:1.15;margin:15px 0 12px}
.hero p{color:#d9dcef;font-size:17px;max-width:560px;margin:0}
.song-title{font-size:20px;font-weight:700;color:#19263d;margin:2px 0 3px}.artist{color:#607086;margin-bottom:12px}
@media(max-width:600px){.hero{padding:25px}.hero h1{font-size:29px}.block-container{padding:1rem}}
</style>''', unsafe_allow_html=True)
page = st.radio('Navigation', ['Discover', 'About the product'], horizontal=True, label_visibility='collapsed')


def product_page():
    st.markdown('<div class="hero"><div class="brand">SONORA / PRODUCT CONCEPT</div><h1>A better next song.</h1><p>A discovery experience built around a simple choice: a song you already love.</p></div>', unsafe_allow_html=True)
    st.subheader('The opportunity')
    st.write('Help music apps offer a shortlist that listeners can explore, understand and adjust. Our proposed value is easier discovery with control over variety and playlist length.')
    a,b,c = st.columns(3)
    a.metric('Start simply', 'One song')
    b.metric('Try before you choose', '30-sec previews')
    c.metric('Shape the session', 'Your time limit')
    st.subheader('What the prototype demonstrates')
    st.write('Live catalog search, suggestions using sound and listening connections, variety controls, feedback and downloadable playlists. Playback is available where a song has a working preview.')
    report = PROJECT/'results/upgraded_evaluation.json'
    if report.exists():
        study = json.loads(report.read_text(encoding='utf-8'))
        old, new = study['methods']['Original two-signal'], study['methods']['Upgraded with variety']
        a,b,c = st.columns(3)
        a.metric('Original recovery', f"{old['recall_at_10']:.1%}")
        b.metric('Upgraded recovery', f"{new['recall_at_10']:.1%}")
        c.metric('Test listeners', study['test_users'])
        st.caption('Recovery means finding a hidden known song among ten recommendations. These are saved offline results, not live customer outcomes. Listening-only scored 24% and remains the strongest recovery baseline.')
    st.subheader('The next step: a measured pilot')
    st.write('Partner with a small music app, agree success measures, and compare the experience with a listening-only baseline. Measure song saves, early skips, return visits, response time and operating cost before deciding whether to expand.')
    st.info('Funding proposal: support product integration and a limited listener pilot. A pilot fee followed by usage-based service pricing is a possible business model; paying customers, revenue and retention improvements have not been established.')
    st.caption('Sonora is a concept brand for this project. Spotify links open the original service; this project is not presented as an official Spotify product.')
    with st.expander('Behind the product'):
        st.write('Sound features compare musical characteristics. Shared listening finds songs played by overlapping listeners. PageRank follows connections between a limited set of candidate songs. A variety step reduces repetition before the list appears.')
        technical = st.checkbox('Open the technical demonstration')
    if technical:
        if not (ROOT/'catalog.sqlite').exists():
            st.info('The local catalog is not ready. Follow the preparation section of the README before opening the technical demonstration.')
        else:
            catalog = Catalog(ROOT/'catalog.sqlite')
            try:
                from music.technical_view import render
                render(catalog, ROOT, st.session_state.get('result_seeds', []))
            finally:
                catalog.close()


def show_song(song):
    st.markdown(f'<div class="song-title">{html.escape(song["name"])}</div><div class="artist">{html.escape(song["artist"])}</div>', unsafe_allow_html=True)
    url = preview_url(song.get('spotify_preview_url'))
    if url:
        # Let the browser load audio on demand; a remote HEAD request can delay the whole list.
        st.audio(url, format='audio/mp3', start_time=0, end_time=30)
        st.caption('30-second preview. If it cannot play, try the Spotify link below.')
    else:
        st.caption('Preview unavailable for this song.')
    link = spotify_link(song.get('spotify_id'))
    if link:
        st.link_button('Open in Spotify', link)


def discover():
    st.markdown('<div class="hero"><div class="brand">SONORA / MADE FOR YOUR NEXT LISTEN</div><h1>Find your next favourite song.</h1><p>Start with a song you love. Explore something new, one preview at a time.</p></div>', unsafe_allow_html=True)
    if not (ROOT/'catalog.sqlite').exists():
        st.info('The music collection is being prepared. Please try again shortly.')
        with st.expander('Setup help for the project owner'):
            st.write('Download the two CSV files and follow the preparation steps in the README, then refresh this page.')
        return
    try:
        engine = get_engine(ROOT/'catalog.sqlite')
    except Exception:
        logging.exception('Could not open serving catalog')
        st.error('We could not load the music collection. Refresh the page and try again. If this continues, ask the project owner to check the saved catalog.')
        return
    for field in ['liked', 'disliked', 'seen', 'basket']:
        if field not in st.session_state: st.session_state[field] = []
    selected = customer_ui.search(engine)
    if selected:
        song = engine.songs[selected]
        st.caption(f"Selected: {song['name']} — {song['artist']}")
    with st.expander('Personalize · optional'):
        variety_label = st.select_slider('How adventurous?', ['Familiar', 'A little variety', 'Explore more'], value='A little variety')
        count = st.selectbox('Songs to suggest', [5,10,15,20], index=1)
        use_duration = st.checkbox('Fit a playlist to my time')
        target_minutes = st.number_input('Time available (minutes)', min_value=5, max_value=180, value=30, step=5) if use_duration else 0
        activity = st.selectbox('Listening mood', ['Any','Calm','Workout','Upbeat'])
        multi = st.checkbox('Start with a few favourites')
        if multi:
            if st.button('Add selected song', disabled=not selected):
                if selected not in st.session_state.basket:
                    if len(st.session_state.basket) < 5: st.session_state.basket.append(selected)
                    else: st.warning('You have five songs. Remove one to make room.')
            st.session_state.basket = st.multiselect('Your favourites (up to five)', st.session_state.basket,
                default=st.session_state.basket, format_func=lambda key: f"{engine.songs[key]['name']} — {engine.songs[key]['artist']}")
        with st.popover('More preferences'):
            artist_limit = st.checkbox('At most two songs per artist')
            fresh = st.checkbox('Avoid songs already shown')
            if st.button('Reset my listening preferences'):
                for field in ['liked','disliked','seen']: st.session_state[field] = []
                st.success('Your feedback and listening history for this session have been cleared.')
            st.caption('Feedback stays in this session. Mood choices use simple music-feature rules.')
    seeds = list(st.session_state.basket) if multi else ([selected] if selected else [])
    if st.button('Find similar songs', type='primary', disabled=not seeds, use_container_width=True):
        with st.spinner('Finding your next listen…'):
            try:
                results = engine.recommend(seeds, count=200 if use_duration else count, balance=.35,
                    variety={'Familiar':0, 'A little variety':.3, 'Explore more':.6}[variety_label],
                    max_per_artist=2 if artist_limit else 0, activity=activity, target_minutes=target_minutes,
                    liked=st.session_state.liked, disliked=st.session_state.disliked,
                    seen=st.session_state.seen if fresh else ())
                st.session_state.results = results
                st.session_state.result_seeds = seeds
                st.session_state.playlist_limit = target_minutes
                st.session_state.seen = sorted(set(st.session_state.seen)|{r['song']['track_id'] for r in results})
            except Exception:
                logging.exception('Recommendation request failed')
                st.error('We could not create your list. Try another song or reset your preferences.')
    if 'results' not in st.session_state:
        st.caption('Search → choose a song → find similar songs. No account needed.')
        return
    st.subheader('Your next listens')
    source_names = ', '.join(engine.songs[key]['name'] for key in st.session_state.result_seeds)
    st.caption(f'Inspired by {source_names}. Your list stays here while you search.')
    results = st.session_state.results
    if not results:
        st.info('No songs fit these preferences. Try Any mood, allow previously shown songs, or choose another starting song.')
        return
    if st.session_state.playlist_limit:
        seconds = sum(r['song'].get('duration_ms') or 0 for r in results)/1000
        st.caption(f"{len(results)} songs · {int(seconds//60)} min {int(seconds%60):02d} sec · within your {st.session_state.playlist_limit}-minute limit. Some time may remain unused.")
    for result in results:
        song = result['song']; key = song['track_id']
        with st.container(border=True):
            show_song(song)
            st.caption(customer_ui.reason(result))
            left,right = st.columns(2)
            if left.button('Liked ✓' if key in st.session_state.liked else 'More like this', key='like_'+key, use_container_width=True):
                st.session_state.liked = list(dict.fromkeys(st.session_state.liked+[key]))[-5:]
                st.session_state.disliked = [k for k in st.session_state.disliked if k != key]
                st.rerun()
            if right.button('Skipped ✓' if key in st.session_state.disliked else 'Skip', key='dislike_'+key, use_container_width=True):
                st.session_state.disliked = list(dict.fromkeys(st.session_state.disliked+[key]))
                st.session_state.liked = [k for k in st.session_state.liked if k != key]
                st.rerun()
    st.caption('Likes and skips shape your next list. Choose Find similar songs to refresh it.')
    st.download_button('Save playlist · CSV', playlist_csv(results), 'sonora_playlist.csv', 'text/csv')
    st.caption('Downloads song names and links. It does not publish a playlist to Spotify.')


if page == 'About the product':
    product_page()
else:
    discover()
