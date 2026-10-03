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
