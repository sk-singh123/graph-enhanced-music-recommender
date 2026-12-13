from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / 'app.py')


def test_missing_catalog_has_next_step(tmp_path, monkeypatch):
    monkeypatch.setenv('ARTIFACTS_DIR', str(tmp_path))
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert 'being prepared' in app.info[0].value
    assert any('Download the two CSV files' in item.value for item in app.markdown)
    app.radio[0].set_value('About the product').run()
    assert not app.exception
    assert any('measured pilot' in item.value for item in app.subheader)


def make_app(tmp_path, monkeypatch):
    import csv

    from music.cli import metadata_catalog
    monkeypatch.setenv('ARTIFACTS_DIR', str(tmp_path))
    with (tmp_path / 'Music Info.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['track_id','name','artist','energy','duration_ms','spotify_preview_url','spotify_id'])
        writer.writeheader()
        writer.writerows([{'track_id': str(i), 'name': f'Song {i}', 'artist':'Test artist', 'energy':.4+i*.01,
                          'duration_ms':180000,'spotify_preview_url':'https://p.scdn.co/mp3-preview/test' if i==1 else '',
                          'spotify_id':str(i).zfill(22)} for i in range(7)])
    metadata_catalog(tmp_path,tmp_path)
    app = AppTest.from_file(APP).run(timeout=30)
    app.session_state['search_title'] = 'Song 0'
    app.session_state['selected_song'] = '0'
    app.run()
    return app


def test_recommend_feedback_duration_and_previews(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch)
    next(b for b in app.button if b.label=='Find similar songs').click().run(timeout=30)
    assert not app.exception
    assert len(app.session_state['results'])==6
    assert all(r['song']['track_id']!='0' for r in app.session_state['results'])
    assert len(app.get('audio'))==1
    assert app.get('audio')[0].proto.end_time==30
    assert any('Preview unavailable' in item.value for item in app.caption)
    key=app.session_state['results'][0]['song']['track_id']
    app.button(key='dislike_'+key).click().run()
    assert key in app.session_state['disliked']
    next(b for b in app.button if b.label=='Find similar songs').click().run()
    assert key not in {r['song']['track_id'] for r in app.session_state['results']}
    next(b for b in app.button if b.label=='Reset my listening preferences').click().run()
    assert app.session_state['disliked']==[]
    next(c for c in app.checkbox if c.label=='Fit a playlist to my time').check().run()
    next(b for b in app.button if b.label=='Find similar songs').click().run()
    assert not app.exception
    assert any('within your 30-minute limit' in item.value for item in app.caption)
    app.radio[0].set_value('About the product').run()
    assert not app.exception
    next(c for c in app.checkbox if c.label=='Open the technical demonstration').check().run()
    assert not app.exception


def test_search_query_clears_selection_without_replacing_results(tmp_path, monkeypatch):
    from music import customer_ui
    app = make_app(tmp_path,monkeypatch)
    next(b for b in app.button if b.label=='Find similar songs').click().run()
    previous = app.session_state['results']
    monkeypatch.setattr(customer_ui,'live_search',lambda **kw: {'title':'Song 2','artist':'','action':'query','selected':None,'event':'query-1'})
    app.run()
    assert not app.exception
    assert app.session_state['selected_song'] is None
    assert app.session_state['results']==previous
    monkeypatch.setattr(customer_ui,'live_search',lambda **kw: {'title':'Song 2','artist':'','action':'select','selected':'2','event':'select-2'})
    app.run()
    assert app.session_state['selected_song']=='2'

