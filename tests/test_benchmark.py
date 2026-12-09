import random
import unittest

import numpy as np

from agents import TabularQ
from benchmark import evaluate, greedy
from relay import BagOfWords, CHANNELS, COMMANDS, MODES, Relay, STEP_LIMIT, TEST_TEMPLATES


class BenchmarkTests(unittest.TestCase):
    def test_task_requires_ordered_commands_and_ends_on_success(self):
        task = Relay(7)
        task.reset()
        self.assertEqual(task.step(COMMANDS.index(f"send via {task.channel}")).reward, -0.10)
        self.assertFalse(task.done)
        for command in ("inspect relay", f"set {task.mode} mode", f"send via {task.channel}"):
            result = task.step(COMMANDS.index(command))
        self.assertTrue(result.succeeded)
        self.assertTrue(result.done)
        self.assertEqual(result.reward, 1.0)
        with self.assertRaises(ValueError):
            task.step(0)

    def test_timeout_has_no_success_and_terminal_target_has_no_bootstrap(self):
        task = Relay(42)
        observation = task.reset()
        for _ in range(STEP_LIMIT):
            result = task.step(COMMANDS.index("clear display"))
        self.assertTrue(result.done)
        self.assertFalse(result.succeeded)

        agent = TabularQ(len(COMMANDS))
        agent.table["future"] = np.full(len(COMMANDS), 99.0)
        agent.learn(observation, 0, -0.10, "future", done=True)
        self.assertAlmostEqual(agent.values(observation)[0], -0.02)

    def test_paraphrases_keep_task_tokens_and_greedy_evaluation_is_read_only(self):
        encoder = BagOfWords()
        task = Relay(123, TEST_TEMPLATES)
        observation = task.reset()
        vector = encoder(observation)
        self.assertTrue(all(token in encoder.indices for token in (*MODES, *CHANNELS)))
        self.assertNotIn("operator", encoder.indices)
        self.assertGreater(vector[encoder.indices[task.mode]], 0)
        self.assertGreater(vector[encoder.indices[task.channel]], 0)
        self.assertGreater(vector[encoder.indices["inspection"]], 0)

        agent = TabularQ(len(COMMANDS))
        self.assertIn(greedy(agent, observation, random.Random(2)), range(len(COMMANDS)))
        self.assertEqual(evaluate(agent, 7, 20, TEST_TEMPLATES),
                         evaluate(None, 7, 20, TEST_TEMPLATES))
        self.assertFalse(agent.table)


if __name__ == "__main__":
    unittest.main()
