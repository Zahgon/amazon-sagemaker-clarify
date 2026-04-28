# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""
A module to register metric functions by decorators. Not supposed to be used outside of the package.
"""
import types
from typing import Callable, List, Any

PRETRAINING_METRIC_FUNCTIONS: List[Callable[..., Any]] = []
POSTTRAINING_METRIC_FUNCTIONS: List[Callable[..., Any]] = []


def pretraining(function):
    """
    Decorator to register a pretraining function.
    :return: The function
    :raise: TypeError: if the actual parameter is not a function.
    :raise: AssertError: if function name is duplicate with an registered one.
    """
    pass


def posttraining(function):
    """
    Decorator to register a posttraining function.
    :return: The function
    :raise: Exception: if the actual parameter is not a function.
    :raise: AssertError: if function name is duplicate with an registered one.
    """
    pass


def __register(metrics, function):
    pass


def all_metrics():
    """
    Collect a list of names of all registered metric functions.
    :return: The name list.
    """
    pretraining_metrics = [x.__name__ for x in PRETRAINING_METRIC_FUNCTIONS]
    posttraining_metrics = [x.__name__ for x in POSTTRAINING_METRIC_FUNCTIONS]
    return pretraining_metrics + posttraining_metrics
