from music.media import preview_url, spotify_link


def test_unavailable_previews_and_identifiers():
    assert preview_url(None) is None
    assert preview_url('https://localhost/a.mp3') is None
    assert preview_url('javascript:alert(1)') is None
    assert spotify_link('bad') is None
    assert spotify_link('09ZQ5TmUG8TSL56n0knqrj').endswith('09ZQ5TmUG8TSL56n0knqrj')
