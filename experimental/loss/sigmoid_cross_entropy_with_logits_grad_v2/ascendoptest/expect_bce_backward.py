#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import importlib.util
import os


def _load_sigmoid_expect_func():
    expect_path = os.path.join(os.path.dirname(__file__), "expect.py")
    spec = importlib.util.spec_from_file_location("sigmoid_expect_module", expect_path)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to load expect.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sigmoid_ce_grad_v2_expect


_sigmoid_ce_grad_v2_expect = _load_sigmoid_expect_func()


def bce_with_logits_backward_expect(*args):
    if len(args) < 3:
        raise ValueError("expect func needs at least grad_output, self, target")

    reduction = None
    if len(args) > 0 and isinstance(args[-1], (str, int)):
        reduction = args[-1]
        inputs = args[:-1]
    else:
        inputs = args

    if len(inputs) == 3:
        grad_output, self_tensor, target = inputs
        weight = None
        pos_weight = None
    elif len(inputs) == 5:
        grad_output, self_tensor, target, weight, pos_weight = inputs
    else:
        raise ValueError("expect func input count must be 3 or 5, got {}".format(len(inputs)))

    if reduction is None:
        reduction = "mean"
    elif isinstance(reduction, int):
        reduction_map = {0: "none", 1: "mean", 2: "sum"}
        reduction = reduction_map.get(reduction, "mean")

    return _sigmoid_ce_grad_v2_expect(self_tensor, target, grad_output, weight, pos_weight, reduction)
