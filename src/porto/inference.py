"""Inference without external sequence padding for the saved Porto model.

Two convolution layers can propagate values from externally padded positions
back into valid boundary positions. Grouping exact sequence lengths preserves
the input semantics of a single-route API prediction while allowing batching.
"""

from collections import defaultdict
from numbers import Integral

import numpy as np
import torch


INFERENCE_POLICY = "length_grouped_unpadded_v1"


def _float32_array(value, name):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu":
            raise ValueError("expected real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real float32-compatible numbers") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite float32 values")
    array = np.ascontiguousarray(array)
    return array if array.flags.writeable else array.copy()


def _model_device(model):
    for name in ("parameters", "buffers"):
        iterator = getattr(model, name, None)
        if iterator is not None:
            first = next(iter(iterator()), None)
            if first is not None:
                return first.device
    return torch.device("cpu")


def predict_seconds(model, sequences, attributes, batch_size=128):
    """Return positive ETA seconds in input order as a float64 vector.

    ``sequences`` is an iterable of numeric arrays with shape ``(N, 4)`` and
    3–256 points. ``attributes`` contains the already scaled model attributes,
    shape ``(len(sequences), 10)``. Inputs are converted to finite float32 values.
    Batches contain one exact length each, without adding any padding positions.

    Callers must put a torch module in evaluation mode first. This function
    never changes model mode, weights, global thread settings, or input arrays.
    Models may return global log1p ETA tensors alone or ``(global, local)``.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be an integer greater than or equal to 1")
    if getattr(model, "training", False):
        raise ValueError("Model must be in evaluation mode; call model.eval() before inference")
    try:
        sequences = list(sequences)
    except TypeError as exc:
        raise ValueError("sequences must be an iterable of (N, 4) arrays") from exc
    clean_sequences = []
    groups = defaultdict(list)
    for index, sequence in enumerate(sequences):
        array = _float32_array(sequence, f"sequences[{index}]")
        if array.ndim != 2 or array.shape[1] != 4 or not 3 <= len(array) <= 256:
            raise ValueError(f"sequences[{index}] must have shape (N, 4), with 3 <= N <= 256")
        clean_sequences.append(array)
        groups[len(array)].append(index)
    attributes = _float32_array(attributes, "attributes")
    if attributes.shape != (len(clean_sequences), 10):
        raise ValueError("attributes must have shape (number of sequences, 10)")

    predictions = np.empty(len(clean_sequences), dtype=np.float64)
    device = _model_device(model)
    with torch.inference_mode():
        for length, indices in groups.items():
            for start in range(0, len(indices), int(batch_size)):
                batch_indices = indices[start:start + int(batch_size)]
                batch_sequences = torch.stack([
                    torch.from_numpy(clean_sequences[index]) for index in batch_indices
                ]).to(device)
                batch_attributes = torch.from_numpy(attributes[batch_indices]).to(device)
                lengths = torch.full((len(batch_indices),), length, dtype=torch.long, device=device)
                output = model(batch_sequences, lengths, batch_attributes)
                if isinstance(output, tuple):
                    if not output:
                        raise ValueError("Model returned an empty output tuple")
                    output = output[0]
                if not isinstance(output, torch.Tensor):
                    raise ValueError("Model global output must be a torch Tensor")
                valid_shapes = {(len(batch_indices),), (len(batch_indices), 1)}
                if output.shape not in valid_shapes and not (output.ndim == 0 and len(batch_indices) == 1):
                    raise ValueError("Model must return exactly one log ETA per sequence")
                if not torch.isfinite(output).all():
                    raise ValueError("Model returned a non-finite log ETA")
                logs = output.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
                seconds = np.expm1(np.clip(logs, -20.0, 18.0))
                if not np.isfinite(seconds).all() or np.any(seconds <= 0):
                    raise ValueError("Model returned a non-finite or non-positive ETA")
                predictions[batch_indices] = seconds
    return predictions


def predict_one_seconds(model, sequence, attributes):
    """Predict one route with a vector of ten already scaled attributes."""
    attributes = _float32_array(attributes, "attributes")
    if attributes.ndim == 1:
        attributes = attributes[None, :]
    return float(predict_seconds(model, [sequence], attributes, batch_size=1)[0])
