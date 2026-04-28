# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convenience facility to access datasets"""
import os
from abc import abstractmethod
from typing import Tuple, List
import logging

import pandas as pd
import pandas.io.common
import urllib.parse
import boto3
import botocore
import textwrap

log = logging.getLogger(__name__)


def cache_dir(*paths) -> str:
    """
    :return: cache directory
    """
    pass


def url_is_remote(url):
    pass


class Dataset:
    def __init__(self, id, source, description):
        self.id = id
        self.source = source
        self.description = description

    @abstractmethod
    def ensure_local(self) -> None:
        pass

    @abstractmethod
    def train(self) -> pd.DataFrame:
        """ "
        :returns: the dataframe for the train dataset
        """

    def test(self) -> pd.DataFrame:
        """ "
        :returns: the dataframe for the test dataset
        """
        pass

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Custom dataset preprocessing"""
        pass


class S3CachedDatasetMixin:
    def __init__(self, id, source):
        self.id = id
        self.source = source
        self.s3handler = S3Handler()

    @staticmethod
    def relative_file(url: str) -> str:
        """
        :return: the relative file from the url path  s3://aaa/bbb ->  bbb  s3://cc/d/ -> ''
        """
        pass

    def cached_filepath(self, file) -> str:
        pass

    def local_path(self):
        pass

    def ensure_local(self) -> None:
        pass


class S3Handler:
    def __init__(self):
        self.s3r = boto3.resource("s3")
        self.s3: botocore.client.S3 = boto3.client("s3")

    @staticmethod
    def url_bucket_key(url) -> Tuple[str, str]:
        pass

    def download(self, s3_url, local) -> None:
        pass

    def changed(self, s3_url, local) -> bool:
        """
        :param local: local file
        :param s3_url: s3://bucket/key of remote file
        :return: False if the size and mtime matches from remote, otherwise True
        """
        pass


class S3Dataset(S3CachedDatasetMixin, Dataset):
    def __init__(self, id, source, description):
        Dataset.__init__(self, id, source, description)
        S3CachedDatasetMixin.__init__(self, id, source)

    def train(self) -> pd.DataFrame:
        pass

    def read_csv_data(self, index_col=False) -> pd.DataFrame:
        pass


class Datasets:
    datasets = {
        "lending_club": S3Dataset(
            "lending_club",
            "s3://sagemaker-clarify-datasets/lending-club/loan.parquet.gz",
            textwrap.dedent("""Lending club dataset"""),
        ),
        "lending_club_small": S3Dataset(
            "lending_club_small",
            "s3://sagemaker-clarify-datasets/lending-club/loan_small.parquet.gz",
            textwrap.dedent("""Lending club dataset. 10K rows."""),
        ),
        "german_lending": S3Dataset(
            "german_lending",
            "s3://sagemaker-clarify-datasets/statlog/german.parquet",
            textwrap.dedent("""German Lending dataset"""),
        ),
        "german_csv": S3Dataset(
            "german_csv",
            "s3://sagemaker-clarify-datasets/statlog/german_data.csv",
            textwrap.dedent("""German Lending dataset"""),
        ),
        "german_predicted_labels": S3Dataset(
            "german_predicted_labels",
            "s3://sagemaker-clarify-datasets/statlog/predicted_labels.csv",
            textwrap.dedent("""German Lending dataset"""),
        ),
    }

    @staticmethod
    def list() -> List[str]:
        pass

    def __call__(self, dataset_name: str) -> Dataset:
        assert (
            dataset_name in self.list()
        ), f"Dataset {dataset_name} is not a known dataset. Use DataSetInventory.list() to get a list of datasets"
        return self.datasets[dataset_name]


def german_lending_readable_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Statlog German lending dataset to have human readable values
    https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)
    """
    pass
