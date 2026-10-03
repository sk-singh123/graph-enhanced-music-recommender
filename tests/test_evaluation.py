from music.evaluation import metrics


def test_metrics_count_hits_once_and_respect_order():
    assert metrics(['a','a'], {'a','b'})['recall_at_10'] == .5
    assert metrics(['a'], {'a'})['ndcg_at_10'] == 1
    assert metrics([], {'a'})['ndcg_at_10'] == 0
    assert metrics(['x','a'], {'a'})['ndcg_at_10'] < 1
