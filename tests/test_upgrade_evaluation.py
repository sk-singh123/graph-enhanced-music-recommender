import pyarrow as pa
import pyarrow.parquet as pq

from music.upgrade_evaluation import sample_users


def test_sampling_is_reproducible_and_uses_training_seeds_only(tmp_path):
    for split in ['train', 'validation', 'test']:
        directory = tmp_path / 'interactions' / f'split={split}'
        directory.mkdir(parents=True)
        rows = [{'user_id': f'u{i}', 'track_id': f'{split}-{i}-{j}'}
                for i in range(30) for j in range(8 if split == 'train' else 1)]
        pq.write_table(pa.Table.from_pylist(rows), directory / 'part.parquet')
    sample, digest = sample_users(tmp_path, 'test', 12, 42)
    assert (sample, digest) == sample_users(tmp_path, 'test', 12, 42)
    assert len(sample) == 12
    assert sample_users(tmp_path, 'test', 12, 43)[1] != digest
    assert all(len(seeds) == 5 and target not in seeds for seeds, target in sample)
    assert all(key.startswith('train-') for seeds, _ in sample for key in seeds)
