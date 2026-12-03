import unittest

from datasets import Dataset

from rlm_train.doc_store import query_metadata
from rlm_train.env import RLMTrainEnv
from rlm_train.prompts import build_rlm_system_prompt


class PaperReadingLimitsTest(unittest.TestCase):
    def test_orchestrated_rollout_messages_use_the_pilot_limits(self):
        env = RLMTrainEnv(
            orchestrator_prompt=True, dataset=Dataset.from_list([{"question": "Pilot fixture"}])
        )
        system, metadata = build_rlm_system_prompt(
            env._system_prompt, query_metadata(["{}", "Body", "Figures"])
        )
        self.assertFalse(
            any(old in system["content"] for old in ("500K", "100K", "~20 prompts", "~20-wide")),
            "orchestrated system prompt still advertises the original capacities",
        )
        self.assertNotRegex(metadata["content"], r"100k tokens")
        for message in (system, metadata):
            self.assertIn("30,000 characters of paper text per sub-call", message["content"])
            self.assertIn("16 paper-reading sub-calls per paper", message["content"])
