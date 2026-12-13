import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv('RUN_GRAPH_TESTS') != '1', reason='Set RUN_GRAPH_TESTS=1 with a dedicated Neo4j database')


def test_bounded_relationship_queries():
    from music.graph import MusicGraph
    graph = MusicGraph()
    try:
        graph.query("CREATE (a:Song:TestMusic {id:'test-seed'}), (b:Song:TestMusic {id:'test-result'}), (t:Tag:TestMusic {id:'test-tag',name:'Test tag'}), (a)-[:HAS_TAG]->(t), (b)-[:HAS_TAG]->(t)")
        result = graph.related('test-seed')
        assert result == {'test-result': 1/30}
        nodes = graph.neighborhood('test-seed')
        assert len(nodes) == 1 and nodes[0]['relationship'] == 'HAS_TAG'
    finally:
        graph.query('MATCH (n:TestMusic) DETACH DELETE n')
        graph.close()
