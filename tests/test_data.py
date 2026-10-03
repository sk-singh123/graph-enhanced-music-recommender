from music.data import clean_song, tokens, number


def test_mapping_and_missing_features():
    song = clean_song({'track_id': ' ORIGINAL ', 'spotify_id': 'SPOTIFY', 'tempo': '125', 'energy': 'bad'})
    assert song['track_id'] == 'ORIGINAL'
    assert song['spotify_id'] == 'SPOTIFY'
    assert song['tempo'] == .5 and song['energy'] is None
    assert number('NaN') is None


def test_tags_are_not_genres():
    song = clean_song({'tags': 'rock, happy,rock', 'genre': 'pop'})
    assert song['tags'] == ['happy', 'rock']
    assert song['genres'] == ['pop']
    assert tokens("['Rock', 'rock']") == ['rock']


def test_inspection_counts_duplicates_and_identifier_coverage(tmp_path):
    from music.data import inspect
    (tmp_path / 'Music Info.csv').write_text('track_id,name,artist,spotify_id\na,Song,Artist,s\na,Song,Artist,s\nb,Other,Artist,\n')
    (tmp_path / 'User Listening History.csv').write_text('track_id,user_id,playcount\na,u,2\nz,u,3\n')
    report = inspect(tmp_path, tmp_path / 'report')
    assert report['songs']['rows'] == 3 and report['songs']['exact_duplicates'] == 1
    assert report['history_tracks_with_metadata'] == 1
    assert report['songs']['missing']['spotify_id'] == 1
