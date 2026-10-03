from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_missing_catalog_has_next_step(tmp_path, monkeypatch):
    monkeypatch.setenv('ARTIFACTS_DIR', str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'app.py')).run(timeout=30)
    assert not app.exception
    assert 'Download the two CSV files' in app.info[0].value


def test_search_and_recommendations_without_preview(tmp_path, monkeypatch):
    import csv
    from music.cli import metadata_catalog
    from music import media
    monkeypatch.setattr(media, 'preview_available', lambda value: False)
    monkeypatch.setenv('ARTIFACTS_DIR', str(tmp_path))
    with (tmp_path / 'Music Info.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['track_id','name','artist','energy'])
        writer.writeheader()
        writer.writerows([{'track_id': str(i), 'name': f'Song {i}', 'artist':'Test artist','energy': .4+i*.01} for i in range(7)])
    metadata_catalog(tmp_path, tmp_path)
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'app.py')).run(timeout=30)
    app.text_input[0].set_value('Song 0').run()
    app.selectbox[0].set_value('0').run()
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert any('Preview unavailable' in item.value for item in app.caption)
    assert len(app.session_state['results']) == 6
    assert all(row['song']['track_id'] != '0' for row in app.session_state['results'])
