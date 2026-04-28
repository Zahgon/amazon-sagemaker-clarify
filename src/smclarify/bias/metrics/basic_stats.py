import logging
from typing import List, Optional, Dict
from smclarify.bias.metrics.common import divide, binary_confusion_matrix
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix
from pandas.api.types import CategoricalDtype
import pandas as pd
from functional import seq

logger = logging.getLogger(__name__)


def confusion_matrix(
    feature: pd.Series,
    sensitive_facet_index: pd.Series,
    positive_label_index: pd.Series,
    positive_predicted_label_index: pd.Series,
) -> List[float]:
    r"""
    Fractions of TP, FP, FN, TN.

    :param feature: input feature
    :param sensitive_facet_index: boolean column indicating sensitive group
    :param positive_label_index: boolean column indicating positive labels
    :param positive_predicted_label_index: boolean column indicating positive predicted labels
    :return fractions of true positives, false positives, false negatives, true negatives for
        the sensitive facet only (sensitive_facet = True)
    """
    pass


def proportion(sensitive_facet_index: pd.Series) -> float:
    r"""
    Proportion of examples in sensitive facet.

    :param sensitive_facet_index: boolean column indicating sensitive group
    :return: the fraction of examples in the sensitive facet.
    """
    pass


def observed_label_distribution(
    feature: pd.DataFrame, sensitive_facet_index: pd.Series, positive_label_index: pd.Series
) -> List[float]:
    r"""
    Distribution of observed label outcomes for sensitive facet

    :param feature: input feature
    :param sensitive_facet_index: boolean column indicating sensitive group
    :param positive_label_index: boolean column indicating positive labels
    :return: List of Proportion of positive and negative label outcomes
    """
    pass


# Model Performance Metrics
def accuracy(TP: int, FP: int, TN: int, FN: int) -> float:
    r"""
    Proportion of inputs assigned the correct predicted label by the model.

    :param: TP Counts of labels which were correctly predicted positive
    :param: FP Counts of labels which were incorrectly predicted positive
    :param: TN Counts of labels which were correctly predicted negative
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Proportion of inputs assigned the correct predicted label by the model.
    """
    pass


def PPL(TP: int, FP: int, TN: int, FN: int) -> float:
    r"""
    Proportion of input assigned in positive predicted label.

    :param: TP: Counts of labels which were correctly predicted positive
    :param: FP: Counts of labels which were incorrectly predicted positive
    :param: TN: Counts of labels which were correctly predicted negative
    :param: FN: Counts of labels which were incorrectly predicted negative
    :return: Proportion of inputs assigned the positive predicted label.
    """
    pass


def PNL(TP: int, FP: int, TN: int, FN: int) -> float:
    r"""
    Proportion of input assigned the negative predicted label.

    :param: TP: Counts of labels which were correctly predicted positive
    :param: FP: Counts of labels which were incorrectly predicted positive
    :param: TN: Counts of labels which were correctly predicted negative
    :param: FN: Counts of labels which were incorrectly predicted negative
    :return: Proportion of inputs assigned the negative predicted label.
    """
    pass


def recall(TP: int, FN: int) -> float:
    r"""
    Proportion of inputs with positive observed label correctly assigned the positive predicted label.

    :param: TP Counts of labels which were correctly predicted positive
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Proportion of inputs with positive observed label correctly assigned the positive predicted label.
    """
    pass


def specificity(TN: int, FP: int) -> float:
    r"""
    Proportion of inputs with negative observed label correctly assigned the negative predicted label.

    :param: FP Counts of labels which were incorrectly predicted positive
    :param: TN Counts of labels which were correctly predicted negative
    :return: Proportion of inputs with negative observed label correctly assigned the negative predicted label.
    """
    pass


def precision(TP: int, FP: int) -> float:
    r"""
    Proportion of inputs with positive predicted label that actually have a positive observed label.

    :param: TP Counts of labels which were correctly predicted positive
    :param: FP Counts of labels which were incorrectly predicted positive
    :return: Proportion of inputs with positive predicted label that actually have a positive observed label.
    """
    pass


def rejection_rate(TN: int, FN: int) -> float:
    r"""
    Proportion of inputs with negative predicted label that actually have a negative observed label.

    :param: TN Counts of labels which were correctly predicted negative
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Proportion of inputs with negative predicted label that actually have a negative observed label.
    """
    pass


def conditional_acceptance(TP: int, FP: int, FN: int) -> float:
    r"""
    Ratio between the positive observed labels and positive predicted labels.

    :param: TP Counts of labels which were correctly predicted positive
    :param: FP Counts of labels which were incorrectly predicted positive
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Ratio between the positive observed labels and positive predicted labels.
    """
    pass


def conditional_rejection(FP: int, TN: int, FN: int) -> float:
    r"""
    Ratio between the negative observed labels and negative predicted labels.

    :param: FP Counts of labels which were incorrectly predicted positive
    :param: TN Counts of labels which were correctly predicted negative
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Ratio between the negative observed labels and negative predicted labels.
    """
    pass


def f1_score(TP: int, FP: int, FN: int) -> float:
    r"""
    Harmonic mean of precision and recall.

    :param: TP Counts of labels which were correctly predicted positive
    :param: FP Counts of labels which were incorrectly predicted positive
    :param: FN Counts of labels which were incorrectly predicted negative
    :return: Harmonic mean of precision and recall.
    """
    pass


# Model Performance Metrics
def multicategory_confusion_matrix(
    label_series: pd.Series, predicted_label_series: pd.Series
) -> Optional[Dict[str, Dict]]:
    """
    Confusion Matrix for categorical label cases.
    :param label_series: Label Data Series
    :param predicted_label_series: Predicted Label Data Series
    :return: Matrix JSON where rows refer to true labels, and columns refer to predicted labels
    """
    pass
