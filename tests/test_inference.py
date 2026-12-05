"""Boundary regressions for exact-length inference; no model artifacts needed."""

import unittest
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from src.porto.inference import predict_one_seconds, predict_seconds


class BoundarySensitiveModel(nn.Module):
    """Biased stacked convolutions followed by packed, valid-point reduction."""

    def __init__(self, tuple_output=True):
        super().__init__()
        self.first = nn.Conv1d(4, 4, 3, padding=1)
        self.second = nn.Conv1d(4, 3, 3, padding=1)
        self.tuple_output = tuple_output
        self.calls = []
        with torch.no_grad():
            self.first.weight.fill_(0.04)
            self.first.bias.fill_(0.2)
            self.second.weight.fill_(0.03)
            self.second.bias.fill_(0.1)

    def forward(self, sequences, lengths, attributes):
        self.calls.append((tuple(sequences.shape), lengths.tolist(), torch.is_inference_mode_enabled()))
        features = torch.relu(self.second(torch.relu(self.first(sequences.transpose(1, 2)))))
        packed = pack_padded_sequence(features.transpose(1, 2), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        restored, _ = pad_packed_sequence(packed, batch_first=True, total_length=sequences.shape[1])
        pooled = restored.sum(dim=(1, 2)) / lengths.to(restored.dtype)
        logs = (2.0 + pooled + attributes[:, 0]).unsqueeze(1)
        return (logs, restored) if self.tuple_output else logs


class FixedOutput:
    def __init__(self, value):
        self.value = value

    def __call__(self, sequences, lengths, attributes):
        return torch.full((len(sequences), 1), self.value, dtype=torch.float64)


class ExactLengthInferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.lengths = [5, 3, 256, 5, 3, 256, 8, 3]
        self.sequences = [rng.uniform(0, 1, (length, 4)).astype(np.float32) for length in self.lengths]
        self.attributes = np.zeros((len(self.sequences), 10), dtype=np.float32)
        self.attributes[:, 0] = np.arange(len(self.sequences)) * 0.07
        self.model = BoundarySensitiveModel().eval()

    def individual_reference(self):
        values = []
        with torch.inference_mode():
            for sequence, attributes in zip(self.sequences, self.attributes):
                logs, _ = self.model(torch.from_numpy(sequence).unsqueeze(0),
                                     torch.tensor([len(sequence)]), torch.from_numpy(attributes).unsqueeze(0))
                values.append(np.expm1(np.clip(logs.item(), -20, 18)))
        return np.asarray(values, dtype=np.float64)

    def test_mixed_lengths_match_individual_unpadded_reference(self):
        expected = self.individual_reference()
        actual = predict_seconds(self.model, self.sequences, self.attributes, batch_size=2)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(actual.dtype, np.dtype("float64"))
        self.assertEqual(actual.shape, (len(self.sequences),))

    def test_external_padding_changes_valid_boundary_predictions(self):
        expected = self.individual_reference()
        with torch.inference_mode():
            logs, _ = self.model(pad_sequence([torch.from_numpy(seq) for seq in self.sequences], batch_first=True),
                                 torch.tensor(self.lengths), torch.from_numpy(self.attributes))
        padded = np.expm1(np.clip(logs.numpy().ravel().astype(np.float64), -20, 18))
        short = np.asarray(self.lengths) < max(self.lengths)
        self.assertGreater(float(np.max(np.abs(padded[short] - expected[short]))), 0.01)
        actual = predict_seconds(self.model, self.sequences, self.attributes)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_output_order_and_batch_size_do_not_change_route_results(self):
        expected = self.individual_reference()
        order = np.asarray([7, 2, 0, 6, 4, 1, 5, 3])
        for size in (1, 2, 128):
            with self.subTest(batch_size=size):
                actual = predict_seconds(self.model, [self.sequences[index] for index in order],
                                         self.attributes[order], batch_size=size)
                np.testing.assert_allclose(actual, expected[order], rtol=1e-6, atol=1e-6)

    def test_batches_have_only_actual_equal_lengths_and_are_bounded(self):
        predict_seconds(self.model, self.sequences, self.attributes, batch_size=2)
        self.assertTrue(self.model.calls)
        for shape, lengths, inference_mode in self.model.calls:
            self.assertLessEqual(shape[0], 2)
            self.assertEqual(shape[2], 4)
            self.assertEqual(lengths, [shape[1]] * shape[0])
            self.assertTrue(inference_mode)
        self.assertEqual(sum(shape[0] for shape, _, _ in self.model.calls), len(self.sequences))
        self.assertEqual({shape[1] for shape, _, _ in self.model.calls}, {3, 5, 8, 256})

    def test_tensor_output_and_single_route_wrapper(self):
        model = BoundarySensitiveModel(tuple_output=False).eval()
        expected = self.individual_reference()[0]
        value = predict_one_seconds(model, self.sequences[0], self.attributes[0])
        self.assertIsInstance(value, float)
        self.assertAlmostEqual(value, expected, places=6)
        self.assertAlmostEqual(predict_one_seconds(model, self.sequences[0], self.attributes[:1]), value, places=8)

    def test_inference_preserves_weights_mode_and_inputs(self):
        before_weights = {key: value.clone() for key, value in self.model.state_dict().items()}
        before_sequences = [sequence.copy() for sequence in self.sequences]
        before_attributes = self.attributes.copy()
        predict_seconds(self.model, self.sequences, self.attributes)
        self.assertFalse(self.model.training)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before_weights[key]))
        for actual, expected in zip(self.sequences, before_sequences):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(self.attributes, before_attributes)

    def test_read_only_cache_views_are_supported_without_tensor_warnings(self):
        for sequence in self.sequences:
            sequence.flags.writeable = False
        self.attributes.flags.writeable = False
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            actual = predict_seconds(self.model, self.sequences, self.attributes)
        self.assertEqual(len(actual), len(self.sequences))
        self.assertFalse(self.attributes.flags.writeable)
        self.assertTrue(all(not sequence.flags.writeable for sequence in self.sequences))

    def test_training_model_is_rejected_without_changing_its_mode(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, "evaluation mode"):
            predict_seconds(self.model, self.sequences, self.attributes)
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.calls)

    def test_invalid_lengths_shapes_and_non_finite_inputs_fail_before_inference(self):
        invalid_sequences = [
            np.zeros((2, 4)), np.zeros((257, 4)), np.zeros((5, 3)),
            np.zeros(4), np.full((5, 4), np.nan), np.full((5, 4), np.inf),
            np.full((5, 4), 1e100), np.full((5, 4), 1j),
        ]
        for sequence in invalid_sequences:
            with self.subTest(shape=sequence.shape), self.assertRaises(ValueError):
                predict_seconds(self.model, [sequence], np.zeros((1, 10)))
        for attributes in (np.zeros(10), np.zeros((1, 9)), np.zeros((2, 10)), np.full((1, 10), np.nan)):
            with self.subTest(attribute_shape=attributes.shape), self.assertRaises(ValueError):
                predict_seconds(self.model, [self.sequences[0]], attributes)
        self.assertFalse(self.model.calls)

    def test_batch_size_must_be_a_positive_integer(self):
        for size in (0, -1, 1.5, True, "2"):
            with self.subTest(batch_size=size), self.assertRaises(ValueError):
                predict_seconds(self.model, self.sequences, self.attributes, batch_size=size)

    def test_invalid_model_outputs_are_rejected(self):
        for log_value in (np.nan, np.inf, -np.inf, -1.0, 0.0):
            with self.subTest(log_value=log_value), self.assertRaises(ValueError):
                predict_seconds(FixedOutput(log_value), [self.sequences[0]], self.attributes[:1])
        for output in ((), [torch.ones(1)], np.ones((1, 1)), torch.ones((1, 2))):
            with self.subTest(output_type=type(output).__name__), self.assertRaises(ValueError):
                predict_seconds(lambda *args: output, [self.sequences[0]], self.attributes[:1])

    def test_log_transform_clipping_uses_float64_seconds(self):
        actual = predict_seconds(FixedOutput(30.0), [self.sequences[0]], self.attributes[:1])
        self.assertEqual(actual[0], np.expm1(18.0))

    def test_empty_collection_returns_empty_float64_vector(self):
        actual = predict_seconds(self.model, [], np.empty((0, 10), dtype=np.float32))
        self.assertEqual(actual.shape, (0,))
        self.assertEqual(actual.dtype, np.dtype("float64"))
        self.assertFalse(self.model.calls)


if __name__ == "__main__":
    unittest.main()
