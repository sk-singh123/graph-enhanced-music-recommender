import pyarrow as pa
import pyarrow.parquet as pq

from music.store import parquet_rows, training_fingerprint


def test_parquet_iteration_is_stable_and_keeps_split_labels(tmp_path):
    folder=tmp_path/'interactions'/'split=train'
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{'track_id':'b'}]),folder/'b.parquet')
    pq.write_table(pa.Table.from_pylist([{'track_id':'a'}]),folder/'a.parquet')
    assert list(parquet_rows(tmp_path/'interactions')) == [{'track_id':'a','split':'train'},{'track_id':'b','split':'train'}]
    before=training_fingerprint(tmp_path)
    pq.write_table(pa.Table.from_pylist([{'track_id':'changed'}]),folder/'b.parquet')
    assert before != training_fingerprint(tmp_path)
