"""Detached reward callable and batched exact-token rollout scoring."""

import json
import math

from neural_rm.data import MANIFEST, file_sha
from neural_rm.encoder import FILES, batch_plan
from neural_rm.train import Head


class RewardScorer:
    """Use the original SFT encoder and the locally fitted regular BT head."""

    def __init__(self, encoder, output, calibrated=True):
        path = output / "reward_head.npz"
        metadata = json.loads((output / "training.json").read_text())
        checkpoint_sha = file_sha(path)
        if (metadata["backbone_sha256"] != FILES["model.safetensors"]
                or metadata["manifest_sha256"] != file_sha(MANIFEST)
                or metadata["checkpoint_sha256"] != checkpoint_sha or metadata["variant"] != "regular"):
            raise ValueError("Head provenance differs from the verified regular BT model")
        self.encoder = encoder
        self.head = Head.load(path)
        self.offset = 0.0
        self.slope = 1.0
        if calibrated:
            calibration = json.loads((output / "calibration.json").read_text())
            if (calibration["training_checkpoint"] != checkpoint_sha or calibration["slope_role"] != "rm_dev"
                    or calibration["offset_role"] != "rm_dev"):
                raise ValueError("Calibration does not match the development-fitted checkpoint")
            self.offset = float(calibration["offset"])
            self.slope = float(calibration["slope"])
        if not math.isfinite(self.offset) or not math.isfinite(self.slope) or self.slope <= 0:
            raise ValueError("Invalid reward calibration")

    def score_ids(self, sequences):
        result = []
        for start, end in batch_plan(sequences):
            raw = self.head.score(self.encoder.features(sequences[start:end]))
            result.extend(float(self.slope * (x - self.offset)) for x in raw)
        if not all(math.isfinite(x) for x in result):
            raise ValueError("Nonfinite detached reward")
        return result

    def score_texts(self, prompt, texts):
        return self.score_ids([self.encoder.text_ids(prompt, text) for text in texts])

    def score_rollouts(self, prompt, completions):
        return self.score_ids([self.encoder.rollout_ids(prompt, item) for item in completions])

    def __call__(self, question, text):
        return self.score_texts(question.prompt, [text])[0]
