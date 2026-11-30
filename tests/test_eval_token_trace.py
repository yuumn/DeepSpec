import json
import unittest
from types import SimpleNamespace

import torch

from deepspec.eval.base_evaluator import DraftProposal, generate_decoding_sample
from deepspec.eval.excel_output import token_cells


class TokenTraceTest(unittest.TestCase):
    def decode(self, *, stop_id, limit):
        # Target emits 2, 3, 4, 5, ... . The first draft misses 3 but guesses
        # the following 4 correctly. The next round predicts 4 again.
        def target(*, position_ids, logits_to_keep=None, **kwargs):
            ids = position_ids + 1
            if logits_to_keep:
                ids = ids[:, -logits_to_keep:]
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 16).float())

        candidates = iter(([8, 4, 9], [4, 5, 6]))

        def propose(*, output_ids, start, **kwargs):
            ids = torch.tensor([next(candidates)])
            return DraftProposal(
                draft_token_count=ids.size(1),
                verify_input_ids=torch.cat((output_ids[:, start:start + 1], ids), dim=1),
                draft_probs=torch.nn.functional.one_hot(ids, 16).float(),
            )

        result = generate_decoding_sample(
            target_model=target, input_ids=torch.tensor([[1, 1]]),
            temperature=0.0, max_proposal_tokens=3, max_new_tokens=limit,
            stop_token_ids=[stop_id], init_context=lambda **kwargs: None,
            propose=propose, update=lambda *args: None, record_drafts=True,
        )
        ids = result.output_ids[0, result.num_input_tokens:].tolist()
        def describe(token_id):
            return {"token_id": token_id}

        return [json.loads(cell) for cell in token_cells(ids, result.draft_rounds, describe)]

    def test_overlapping_attempts_and_accepted_eos(self):
        cells = self.decode(stop_id=5, limit=10)
        self.assertEqual([c["token_id"] for c in cells], [2, 3, 4, 5])
        self.assertEqual(cells[0]["drafts"], [])
        self.assertEqual(cells[1]["drafts"][0]["verification"], "rejected")
        self.assertEqual(cells[2]["drafts"], [
            {"round": 1, "position": 2, "token_id": 4, "correct": True, "verification": "unverified"},
            {"round": 2, "position": 1, "token_id": 4, "correct": True, "verification": "accepted"},
        ])
        self.assertEqual([g["correct"] for g in cells[3]["drafts"]], [False, True])

    def test_initial_eos_and_length_cutoff(self):
        self.assertEqual(self.decode(stop_id=2, limit=10), [{"token_id": 2, "drafts": []}])
        cells = self.decode(stop_id=5, limit=3)
        self.assertEqual([c["token_id"] for c in cells], [2, 3, 4])
        self.assertEqual(len(cells[-1]["drafts"]), 2)
