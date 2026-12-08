"""Tests for the cache. Ollama is not needed: we use small fake vectors."""

import os
import tempfile
import unittest

from backend import cache


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        cache.DB_PATH = os.path.join(self.folder.name, "test.db")

    def tearDown(self):
        self.folder.cleanup()

    def test_similar_question_is_found(self):
        cache.save("capital of France", [1, 0], "Paris", 10)
        self.assertEqual(cache.find([0.99, 0.1])["answer"], "Paris")

    def test_different_question_is_not_found(self):
        cache.save("capital of France", [1, 0], "Paris", 10)
        self.assertIsNone(cache.find([0, 1]))

    def test_old_answer_is_not_used(self):
        cache.save("q", [1, 0], "a", 10)
        cache.run("UPDATE answers SET created = 0")
        self.assertIsNone(cache.find([1, 0]))

    def test_clear(self):
        cache.save("q", [1, 0], "a", 10)
        cache.clear()
        self.assertIsNone(cache.find([1, 0]))

    def test_stats_and_alerts(self):
        cache.log("q", "a", tokens=10_000_000)
        cache.log("q", "a", hit=True, tokens=100)
        cache.log("q", error="boom")
        s = cache.stats()
        self.assertEqual((s["total"], s["hits"], s["misses"], s["errors"]), (3, 1, 1, 1))
        self.assertEqual(len(s["alerts"]), 2)


if __name__ == "__main__":
    unittest.main()
