# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bias detection in datasets"""
import logging
import json
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Tuple

import pandas as pd

import smclarify
import smclarify.bias.metrics
from smclarify.bias.metrics import common, basic_stats

logger = logging.getLogger(__name__)


class Column:
    def __init__(self, name: str):
        self.name = name


class FacetColumn(Column):
    def __init__(self, name: str, sensitive_values: Optional[List[Any]] = None):
        """
        initialize facet column name and  facet_values if present
        :param name: str
        :param sensitive_values: list of values indicating categories or threshold
        """
        super().__init__(name)
        self.sensitive_values = sensitive_values


class FacetContinuousColumn(Column):
    def __init__(self, name, interval_indices: pd.IntervalIndex):
        """
        :param name: Name of the column
        :param interval_indices: thresholds for binning.
        """
        super().__init__(name)
        self.interval_indices = interval_indices


class LabelColumn(Column):
    def __init__(self, name: str, series: pd.Series, positive_label_values: Optional[Any] = None):
        """
        initialize the label column with name, data  and positive values
        :param data: data series for the label column
        :param positive_label_values: positive label values for target column
        """
        super().__init__(name)
        self.series = series
        self.positive_label_values = positive_label_values


class ProblemType(Enum):
    """Type of problem deduced from the label values"""

    BINARY = 0
    REGRESSION = 1
    MULTICLASS = 2
    OTHER = 3


class StageType(Enum):
    """Stage Types in which bias metrics is calculated"""

    PRE_TRAINING = "pre_training"
    POST_TRAINING = "post_training"


class MetricResult:
    """Metric Result with name, description and computed metric values"""

    def __init__(self, name: str, description: str, value: Optional[float]):
        self.name = name
        self.description = description
        self.value = value


class MetricError(MetricResult):
    """Metric Result with name, description and computed metric value and error"""

    def __init__(self, name: str, description: str, value: Optional[float] = None, error: Exception = None):  # type: ignore
        super().__init__(name, description, value)
        self.error = str(error)


class FacetReport:
    """Facet Report with facet value_or_threshold and list MetricResult objects"""

    def __init__(self, facet_value_or_threshold: str, metrics: List[MetricResult]):
        self.value_or_threshold = facet_value_or_threshold
        self.metrics = metrics

    def to_json(self):
        pass


class ModelPerformanceReport:
    """Model Performance Report with label name, list of MetricResult objects,
    (multi-class) confusion_matrix, binary_confusion_matrix"""

    def __init__(
        self,
        label_name: str,
        metrics: List[MetricResult],
        binary_confusion_matrix: List[float],
        multicategory_confusion_matrix: Optional[Dict] = None,
    ):
        self.label = label_name
        self.model_performance_metrics = metrics
        self.binary_confusion_matrix = binary_confusion_matrix
        if multicategory_confusion_matrix:
            self.confusion_matrix = multicategory_confusion_matrix

    def to_json(self):
        pass


def problem_type(labels: pd.Series) -> ProblemType:
    """
    :returns: problem type according to heuristics on the labels. So far only binary classification is supported.
    """
    pass


def _column_list_to_str(xs: List[Any]) -> str:
    """
    Format a metric name from multiple aggregated columns
    :returns: joint string separated by commas.
    """
    pass


def inf_as_str(obj: Dict) -> Dict:
    """Checks each dict passed to this function if it contains the key "value" with infinity float value assigned

    :param obj: The object to decode
    :return: The new dictionary with change in value from float('inf') to "Infinity"
    """
    pass


def fetch_metrics_to_run(full_metrics: List[Callable[..., Any]], metric_names: List[str]):
    """
    Validates the list of metric names passed and returns the callable methods for them
    :param full_metrics:
    :param metric_names:
    :return: List[Callable..] methods
    """
    pass


def _interval_index(data: pd.Series, thresholds: Optional[List[Any]]) -> pd.IntervalIndex:
    """
    Creates a Interval Index from list of threshold values. See pd.IntervalIndex.from_breaks
    Ex. [0,1,2] -> [(0, 1], (1,2]]
    :param data: input data series
    :param thresholds: list of int or float values defining the threshold splits
    :return: pd.IntervalIndex
    """
    pass


def _positive_predicted_index(
    predicted_label_data: pd.Series,
    predicted_label_datatype: common.DataType,
    label_data: pd.Series,
    label_datatype: common.DataType,
    positive_label_values: List[Any],
) -> pd.Series:
    """
    creates a list of bool series for positive predicted label index based on the input data type,
    list of positive label values or intervals

    :param predicted_label_data: input data for predicted label column
    :param predicted_label_datatype: data type of the predicted label data
    :param label_data: input data for label column
    :param label_datatype:  input data for the label column
    :param positive_label_values: list of positive label values
    :return: list of positive predicted label index series
    """
    pass


def _positive_label_index(
    data: pd.Series, data_type: common.DataType, positive_values: List[Any]
) -> Tuple[pd.Series, str]:
    """
    creates a list of bool series for positive label index based on the input data type, list of positive
    label values or intervals

    :param data: input data for label column
    :param data_type: DataType of the label series data
    :param positive_values: list of positive label values
    :return: list of positive label index series, positive_label_values or intervals
    """
    pass


def label_value_or_threshold(label_series: pd.Series, positive_values: List[Any]) -> str:
    """
    Fetch label values or threshold intervals for the input label data and label values
    :param label_series: label column data
    :param positive_values: list of positive label values
    :return: string with category values or threshold indices seperated with ','
    """
    pass


def _categorical_data_idx(col: pd.Series, positive_values: List[Any]) -> pd.Series:
    """
    Converts `col` series to True / False based on the `positive_values`.

    If no True values found, it tries converting elements of the `positive_value`
    to the data type of the series' elements.

    :param col: input data series
    :param positive_values: list of category values to generate boolean index
    :returns: a boolean series where data_values are present in col as True
    """
    pass


def _continuous_data_idx(x: pd.Series, data_threshold_index: pd.IntervalIndex) -> pd.Series:
    """
    returns bool Series after checking threshold index for each value from input
    :param x:
    :param data_threshold_index: group of threshold intervals
    :return: boolean Series of data against threshold interval index
    """
    pass


def _categorical_metric_call_wrapper(
    metric: Callable,
    df: pd.DataFrame,
    feature: pd.Series,
    facet_values: Optional[List[Any]],
    positive_label_index: pd.Series,
    positive_predicted_label_index: pd.Series,
    group_variable: pd.Series,
) -> MetricResult:
    """
    Dispatch calling of different metric functions with the correct arguments
    Calculate CI from a list of values or 1 vs all
    """
    pass


def _continuous_metric_call_wrapper(
    metric: Callable,
    df: pd.DataFrame,
    feature: pd.Series,
    facet_threshold_index: pd.IntervalIndex,
    positive_label_index: pd.Series,
    positive_predicted_label_index: pd.Series,
    group_variable: pd.Series,
) -> MetricResult:
    """
    Dispatch calling of different metric functions with the correct arguments and bool facet data
    """
    pass


def _model_performance_metric_call_wrapper(
    feature: pd.DataFrame, positive_label_index: pd.Series, positive_predicted_label_index: pd.Series
) -> List[MetricResult]:
    """
    Wrapper function to invoke model performance metric methods and collect results as MetricResult objects
    :param feature: input dataframe
    :param positive_label_index:
    :param positive_predicted_label_index:
    :return:
    """
    pass


def model_performance_report(df: pd.DataFrame, label_column: LabelColumn, predicted_label_column: LabelColumn) -> Dict:
    """
    Generate model performance report on a dataset.
    :param df: Dataset as a pandas.DataFrame
    :param label_column: description of column which has the labels.
    :param predicted_label_column: description of column with predicted labels
    :return: a dictionary with metrics for different label values
    """
    pass


def _metric_name_comparator(e):
    pass


def bias_report(
    df: pd.DataFrame,
    facet_column: FacetColumn,
    label_column: LabelColumn,
    stage_type: StageType,
    predicted_label_column: Optional[LabelColumn] = None,
    metrics: List[Any] = ["all"],
    group_variable: Optional[pd.Series] = None,
) -> List[Dict]:
    """
    Run full bias report on a dataset.

    The report computes the bias metric for multi-facet, and multi-class inputs by
    computing the sensitive_facet_index, positive_label_index, and positive_predicted_label_index by collapsing the
    multiple categories into two, as indicated by the facet_column, label_column, and predicted_label_column respectively.

    :param df: Dataset as a pandas.DataFrame
    :param facet_column: description of column to consider for Bias analysis
    :param label_column: description of column which has the labels.
    :param stage_type: pre_training or post_training for which bias metrics is computed
    :param predicted_label_column: description of column with predicted labels
    :param metrics: list of metrics names to provide bias metrics
    :param group_variable: data series for the group variable
    :return: list of dictionaries with metrics for different label values
    """
    pass


def bias_basic_stats(
    df: pd.DataFrame,
    facet_column: FacetColumn,
    label_column: LabelColumn,
    stage_type: StageType,
    predicted_label_column: Optional[LabelColumn] = None,
) -> List[Dict]:
    """Computes size and confusion matrix.

    :param df: Dataset as a pandas.DataFrame
    :param facet_column: description of column to consider for Bias analysis
    :param label_column: description of column which has the labels.
    :param stage_type: pre_training or post_training for which bias metrics is computed
    :param predicted_label_column: description of column with predicted labels
    :param metrics: list of metrics names to provide bias metrics
    :param group_variable: data series for the group variable

    :return: list of dictionaries with stats (size and confusion matrix) for each label value."""
    pass


def _report(
    df: pd.DataFrame,
    facet_column: FacetColumn,
    label_column: LabelColumn,
    stage_type: StageType,
    methods: List[Callable],
    predicted_label_column: Optional[LabelColumn] = None,
    group_variable: Optional[pd.Series] = None,
) -> List[Dict]:
    """
    Run full bias report on a dataset.

    The report computes the bias metric for multi-facet, and multi-class inputs by
    computing the sensitive_facet_index, positive_label_index, and positive_predicted_label_index by collapsing the
    multiple categories into two, as indicated by the facet_column, label_column, and predicted_label_column respectively.

    :param df: Dataset as a pandas.DataFrame
    :param facet_column: description of column to consider for Bias analysis
    :param label_column: description of column which has the labels.
    :param stage_type: pre_training or post_training for which bias metrics is computed
    :param methods: list of methods to provide metrics.
    :param predicted_label_column: description of column with predicted labels
    :param group_variable: data series for the group variable
    :return: list of dictionaries with metrics for different label values
    """
    pass


def _do_report(
    methods: List[Callable],
    df: pd.DataFrame,
    facet_data_type: common.DataType,
    facet_data_series: pd.Series,
    sensitive_facet_values: Optional[List[Any]],
    positive_label_index: pd.Series,
    positive_predicted_label_index: Optional[pd.Series] = None,
    group_variable: Optional[pd.Series] = None,
) -> List[Dict]:
    """
    Run full bias report on a dataset for real.

    :param methods: list of methods to provide metrics.
    :param df: Dataset of features (no facet column, label column or predicted label column).
    :param facet_data_series: facet data series
    :param facet_data_type: data type of the facet data series.
    :param sensitive_facet_values: list of values indicating categories or threshold
    :param positive_label_index: positive label index series
    :param positive_predicted_label_index: positive predicted label index series
    :param group_variable: data series for the group variable
    :return: list of dictionaries with metrics for different label values
    """
    pass
