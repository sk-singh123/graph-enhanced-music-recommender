import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv('RUN_SPARK_TESTS') != '1', reason='Set RUN_SPARK_TESTS=1 with Java and Spark installed')


def test_split_and_candidates_do_not_use_held_out_interactions():
    from pyspark.sql import SparkSession

    from music.pipeline import related_pairs, split_interactions
    spark = SparkSession.builder.master('local[2]').appName('Leakage check').config('spark.sql.shuffle.partitions',2).getOrCreate()
    try:
        # The pipeline uses JVM SQL expressions; this fixture does too, without Python worker setup.
        frame = spark.sql("SELECT user_id, cast(id as string) track_id, cast(id+1 as double) playcount FROM range(8) CROSS JOIN VALUES ('u'),('v') AS users(user_id)")
        split = split_interactions(frame)
        train = split.filter("split='train'")
        held = split.filter("split<>'train'")
        assert train.join(held, ['user_id','track_id']).count() == 0
        assert train.count() == 12 and held.count() == 4
        pairs = related_pairs(train, cap=3, neighbors=2)
        assert pairs.filter('source=target').count() == 0
        assert not pairs.groupBy('source').count().filter('count>2').count()
        assert pairs.join(train.selectExpr('track_id as source').distinct(), 'source', 'left_anti').count() == 0
    finally: spark.stop()
