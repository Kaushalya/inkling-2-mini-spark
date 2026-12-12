import unittest

from scripts.check_quality import CASES, check_query


class TestQuality(unittest.TestCase):
    def test_fixtures(self):
        queries = {
            "totals": "SELECT user_id, SUM(amount) FROM events GROUP BY user_id HAVING SUM(amount)>0 ORDER BY user_id",
            "latest": "SELECT user_id, amount FROM events WHERE id IN (SELECT MAX(id) FROM events GROUP BY user_id) ORDER BY user_id",
            "rank": "SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY amount DESC,id) AS r FROM events) WHERE r=1 ORDER BY id",
            "running": "SELECT id, SUM(amount) OVER (PARTITION BY user_id ORDER BY id) FROM events ORDER BY id",
        }
        for name, query in queries.items():
            with self.subTest(name=name):
                self.assertTrue(check_query(query, CASES[name][1]))

    def test_restrict_queries(self):
        for query in [
            "DELETE FROM events",
            "ATTACH DATABASE ':memory:' AS other",
            "SELECT 1; SELECT 2",
            "SELECT 1 AS x FROM sqlite_master",
            "SELECT length('a')",
            "SELECT 1 UNION ALL SELECT 2",
        ]:
            with self.subTest(query=query):
                self.assertFalse(check_query(query, [[(1,)], [(1,)]]))
