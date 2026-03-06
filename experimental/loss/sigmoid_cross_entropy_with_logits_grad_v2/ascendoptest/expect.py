#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from ml_dtypes import bfloat16


def _parse_args(args):
    if len(args) < 3:
        raise ValueError("expect func needs at least predict, target, dout")

    reduction = None
    if len(args) > 0 and isinstance(args[-1], str):
        reduction = args[-1]
        inputs = args[:-1]
    else:
        inputs = args

    if len(inputs) == 3:
        predict, target, dout = inputs
        weight = None
        pos_weight = None
    elif len(inputs) == 5:
        predict, target, dout, weight, pos_weight = inputs
    else:
        raise ValueError("expect func input count must be 3 or 5, got {}".format(len(inputs)))

    if reduction is None:
        reduction = "mean"
    return predict, target, dout, weight, pos_weight, reduction


def sigmoid_ce_grad_v2_expect(*args):
    predict, target, dout, weight, pos_weight, reduction = _parse_args(args)

    out_dtype = predict.dtype

    predict_f = predict.astype(np.float32)
    target_f = target.astype(np.float32)
    dout_f = dout.astype(np.float32)

    sigmoid = 1.0 / (1.0 + np.exp(-predict_f))

    if pos_weight is not None:
        pos_weight_f = pos_weight.astype(np.float32)
        pos_weight_b = np.broadcast_to(pos_weight_f, predict_f.shape)
        tmp = pos_weight_b * target_f
        grad = (tmp - target_f + 1.0) * sigmoid - tmp
    else:
        grad = sigmoid - target_f

    grad = grad * dout_f

    if weight is not None:
        weight_f = weight.astype(np.float32)
        weight_b = np.broadcast_to(weight_f, predict_f.shape)
        grad = grad * weight_b

    if reduction == "mean":
        grad = grad / float(predict_f.size)
    elif reduction == "sum":
        grad = grad
    else:
        grad = grad

    if out_dtype == np.float16:
        return [grad.astype(np.float16)]
    if out_dtype == bfloat16:
        return [grad.astype(bfloat16)]
    return [grad.astype(np.float32)]
