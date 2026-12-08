"""Tests for the cache. Ollama is not needed: we use small fake vectors."""

import os
import tempfile
import unittest

from backend import cache


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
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
        collection = cache.answers()
        saved = collection.get(include=["metadatas"])
        old = dict(saved["metadatas"][0], created=0)
        collection.update(ids=saved["ids"], metadatas=[old])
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

    def test_different_numbers_are_not_reused(self):
        cache.save("what is 5 + 5", [1, 0], "10", 10)
        self.assertIsNone(cache.find([1, 0], "what is 5 + 6"))
        self.assertIsNotNone(cache.find([1, 0], "tell me 5 + 5"))

    def test_time_questions_are_detected(self):
        self.assertTrue(cache.changes_with_time("What is the weather today?"))
        self.assertFalse(cache.changes_with_time("What do you know about Python?"))

    def test_wrong_answer_can_be_removed(self):
        cache.save("q", [1, 0], "bad", 10)
        cache.remove("q")
        self.assertIsNone(cache.find([1, 0]))

    def test_only_newest_answers_are_kept(self):
        cache.MAX_ANSWERS = 2
        for name, vector in [("a", [1, 0, 0]), ("b", [0, 1, 0]), ("c", [0, 0, 1])]:
            cache.save(name, vector, name, 1)
        self.assertIsNone(cache.find([1, 0, 0]))
        self.assertIsNotNone(cache.find([0, 0, 1]))

    def test_opposite_words_are_not_reused(self):
        cache.save("sort a list in ascending order", [1, 0], "sorted()", 10)
        self.assertIsNone(cache.find([1, 0], "sort a list in descending order"))
        self.assertIsNotNone(cache.find([1, 0], "how to sort a list ascending"))

    def test_follow_up_questions_are_detected(self):
        self.assertTrue(cache.is_follow_up("explain it with an example"))
        self.assertTrue(cache.is_follow_up("why?"))
        self.assertFalse(cache.is_follow_up("What is a linked list in C?"))

    def test_each_chat_has_its_own_history(self):
        first = cache.new_chat("What is a stack?")
        second = cache.new_chat("What is a queue?")
        cache.add_message(first, "user", "What is a stack?")
        cache.add_message(second, "user", "What is a queue?")
        self.assertEqual([m["content"] for m in cache.messages(first)], ["What is a stack?"])
        self.assertEqual([c["title"] for c in cache.chats()],
                         ["What is a queue?", "What is a stack?"])

    def test_delete_chat(self):
        chat = cache.new_chat("q")
        cache.add_message(chat, "user", "q")
        cache.delete_chat(chat)
        self.assertEqual((cache.chats(), cache.messages(chat)), ([], []))

    def test_settings_are_saved(self):
        self.assertEqual(cache.settings(), {"similarity": 0.90, "hours": 24})
        cache.change_settings(0.95, 2)
        self.assertEqual(cache.settings(), {"similarity": 0.95, "hours": 2})

    def test_benchmark_compares_cache_and_model_time(self):
        cache.log("q", "a", ms=2000)
        cache.log("q", "a", hit=True, ms=100)
        s = cache.stats()
        self.assertEqual((s["model_ms"], s["cache_ms"]), (2000, 100))


if __name__ == "__main__":
    unittest.main()
