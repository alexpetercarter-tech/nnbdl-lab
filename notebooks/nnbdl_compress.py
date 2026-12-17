"""Compression helpers for Session 5 (part 1: pruning)."""
import numpy as np
import keras

def dense_layers(model):
    return [l for l in model.layers
            if isinstance(l, keras.layers.Dense)]

def magnitude_masks(model, sparsity):
    """Zero the smallest weights of each Dense kernel."""
    masks = []
    for layer in dense_layers(model):
        kernel, bias = layer.get_weights()
        cut = np.quantile(np.abs(kernel), sparsity)
        mask = (np.abs(kernel) > cut).astype("float32")
        layer.set_weights([kernel * mask, bias])
        masks.append(mask)
    return masks

class KeepMasks(keras.callbacks.Callback):
    """Re-applies the masks after each training batch."""
    def __init__(self, masks):
        super().__init__()
        self.masks = masks

    def on_train_batch_end(self, batch, logs=None):
        for layer, mask in zip(dense_layers(self.model),
                               self.masks):
            kernel, bias = layer.get_weights()
            layer.set_weights([kernel * mask, bias])

def sparsity_of(model):
    w = np.concatenate([l.get_weights()[0].ravel()
                        for l in dense_layers(model)])
    return float(np.mean(w == 0))


# ---- part 2: conversion and LiteRT evaluation ----
import tempfile, time
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

def to_tflite(model, mode="float32", rep_data=None):
    tmp = tempfile.mkdtemp()
    model.export(tmp, verbose=False)
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
    if mode in ("dynamic", "int8"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "int8":
        conv.representative_dataset = lambda: (
            [rep_data[i:i + 1]] for i in range(200))
        conv.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()

def tflite_eval(blob, X, y):
    """Accuracy and median latency per image (ms)."""
    it = Interpreter(model_content=blob)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    scale, zero = inp["quantization"]
    preds, times = [], []
    for row in X:
        x = row[None, :]
        if inp["dtype"] == np.int8:
            x = np.round(x / scale + zero).astype(np.int8)
        t0 = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        preds.append(it.get_tensor(out["index"]).argmax())
        times.append(time.perf_counter() - t0)
    acc = float(np.mean(np.array(preds) == y))
    return acc, 1000 * float(np.median(times))
