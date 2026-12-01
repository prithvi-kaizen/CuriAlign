"""Pure token-mask checks for the GPU encoder's input contract."""

import unittest

import numpy as np

from neural_rm.tokens import padded, terminal_ids


class EncoderContract(unittest.TestCase):
    def test_trailing_eos_and_bos_alias(self):
        eos = 100257
        prefix = (eos, 5, 8)
        self.assertEqual(terminal_ids(prefix, [19, eos, eos], eos), (*prefix, 19, eos))
        self.assertEqual(terminal_ids(prefix, [], eos), (*prefix, eos))
        self.assertEqual(terminal_ids(prefix, [19, eos, 3], eos), (*prefix, 19, eos, 3, eos))
        with self.assertRaises(ValueError):
            terminal_ids((), [19], eos)

    def test_masks_use_lengths_even_when_valid_token_equals_pad_id(self):
        ids, lengths, mask = padded([(8, 99, 11), (8, 11)], 99)
        np.testing.assert_array_equal(ids, [(8, 99, 11), (8, 11, 99)])
        np.testing.assert_array_equal(lengths, [3, 2])
        np.testing.assert_array_equal(mask, [(True, True, True), (True, True, False)])
        with self.assertRaises(ValueError):
            padded([()], 99)


if __name__ == "__main__":
    unittest.main()
