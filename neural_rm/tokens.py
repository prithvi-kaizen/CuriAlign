"""EOS and right-padding conventions shared by reward encoding and tests."""

import numpy as np


def terminal_ids(prefix, answer_ids, eos):
    """Keep the sampled-prompt boundary and exactly one trailing termination token."""
    if not prefix:
        raise ValueError("No prompt tokens")
    end = len(answer_ids)
    while end and answer_ids[end - 1] == eos:
        end -= 1
    return (*prefix, *answer_ids[:end], eos)


def padded(ids, pad):
    if not ids or any(not seq for seq in ids):
        raise ValueError("Cannot pool an empty sequence or batch")
    lengths = np.array([len(seq) for seq in ids], dtype=np.int32)
    tokens = np.full((len(ids), int(max(lengths))), pad, dtype=np.int32)
    for i, seq in enumerate(ids):
        tokens[i, :lengths[i]] = seq
    return tokens, lengths, np.arange(tokens.shape[1]) < lengths[:, None]
