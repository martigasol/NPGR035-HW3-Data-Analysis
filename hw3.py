
from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Sequence, Union, Tuple
import lzma
import pickle
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import sklearn.metrics
import seaborn

class DataStorage:

    FEATURES_KEY = "segmentation_features"
    LABELS_KEY = "segmentation_labels_num"
    FEATURE_NAMES_KEY = "feature_names"

    def __init__(
            self,
            features : np.ndarray,
            labels : np.ndarray,
            feature_names : np.ndarray = None,
            label_names : Sequence[str] = None
        ) -> None:
        """
        Initialises the instance with data arrays.

        Arguments:
        - 'features' - Data feature values.
        - 'labels' - Data labels.
        - 'feature_names' - The names of the features.
        - 'label_names' - The names of the class labels.
        """
        self.features = features
        self.data_count : int = self.features.shape[0]
        self.feature_count : int = self.features.shape[1]
        self.labels = labels
        self.feature_names = feature_names
        self.label_names = label_names

    def get_subset(self, indices : np.ndarray) -> DataStorage:
        """
        Creates a new instance of this class with a subset of the data at the given indices.

        Arguments:
        - 'indices' - Indices to the subset of the data.

        Returns:
        - New instance of the class with data selected according to 'indices'.
        """
        return DataStorage(
            self.features[indices],
            self.labels[indices],
            self.feature_names,
            self.label_names
        )

    @classmethod
    def from_file(cls, data_path : Path) -> DataStorage:
        """
        Loads the data from the given file.

        Arguments:
        - 'data_path' - Path to the file with the segmentation data.

        Returns:
        - An instance of this class with the data from the given file.
        """
        # Load the matlab file.
        data = scipy.io.loadmat(data_path)
        # Extract the feature values.
        features : np.ndarray = data[DataStorage.FEATURES_KEY]
        # Numerical labels in 1D array starting at index 0. 
        labels : np.ndarray = (data[DataStorage.LABELS_KEY] - 1).ravel()
        # Extract the feature names - this is a nested array.
        feature_names : np.ndarray = data[DataStorage.FEATURE_NAMES_KEY]       
        # Names of the classes from 0 to 6.
        label_names : List[str] = [
            "BRICKFACE", "CEMENT", "FOLIAGE", "GRASS", "PATH", "SKY", "WINDOW"
        ]
        return cls(features, labels, feature_names, label_names)

class DataAnalysis:

    def __init__(self, rng : np.random.RandomState, args : argparse.Namespace) -> None:
        """
        Initialises the base class for data analysis classes.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        """
        self._rng = rng
        self._args = args

    def save(self, path : Union[Path, str], model : object) -> None:
        """
        Saves the given object, possibly a model or a list of models using pickle.

        Arguments:
        - 'path' - Path with the file name where the given object will be saved.
        - 'model' - Object to save using pickle.
        """
        with lzma.open(path, "wb") as model_file:
            pickle.dump(model, model_file)

    def load(self, path : Union[Path, str]) -> object:
        """
        Loads the pickled object from the given file.

        Arguments:
        - 'path' - Path with the file name to load.

        Returns:
        - 'The unpickled object.'
        """
        with lzma.open(path, "rb") as model_file:
            model = pickle.load(model_file)
        return model

class FeatureAnalysis(DataAnalysis):

    def __init__(self, rng : np.random.RandomState, args : argparse.Namespace) -> None:
        """
        Initialises the class for feature analysis and transformation.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        """
        super().__init__(rng, args)

    def fit(self, data : DataStorage) -> None:
        """Implementation of feature selection/transformation fitting."""
        raise NotImplementedError()

    def transform(self, data : DataStorage) -> np.ndarray:
        """Application of feature selection/transformation."""
        # NOTE: Do not forget to apply your final feature selection/transformation on
        # the data before both training and testing.
        raise NotImplementedError()

    def analyze(self, train_data_path : Path) -> None:
        """Implementation of feature analysis."""
        # TODO: You should implement your feature analysis and visualisation here.
        # - This method is only for finding an appropriate feature selection or
        #   transformation, its parameters, and its visualisation.
        data : DataStorage = DataStorage.from_file(train_data_path)
        raise NotImplementedError("Feature analysis implementation is missing!")

class ClusterAnalysis(DataAnalysis):

    def __init__(self, rng : np.random.RandomState, args : argparse.Namespace) -> None:
        """
        Initialises the class for cluster analysis.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        """
        super().__init__(rng, args)
        self._feature_processor = FeatureAnalysis(self._rng, self._args)

    def analyze(self, train_data_path : Path) -> None:
        """Implementation of cluster analysis."""
        # TODO: You should implement your cluster analysis and visualisation here.
        data : DataStorage = DataStorage.from_file(train_data_path)
        raise NotImplementedError("Cluster analysis implementation is missing!")

class ModelAnalysis(DataAnalysis):

    def __init__(
            self,
            rng : np.random.RandomState,
            args : argparse.Namespace,
            evaluate_on_train : bool = False
        ) -> None:
        """
        Initialises the class for machine learning model analysis.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        - 'evaluate_on_train' - Whether the implementation should be tested on the train data.
        """
        super().__init__(rng, args)
        self._evaluate_on_train = evaluate_on_train
        self._feature_processor = FeatureAnalysis(self._rng, self._args)

    def train(self, data_path : Path, search : bool = False) -> None:
        """Implementation of model training and parameter search."""
        # TODO: You should implement your parameter search and training of the selected
        # models in this function.
        # - If 'search' is 'False' then you should simply train your models with the best
        #   parameters that you discovered - possibly with hard-coded values.
        # - Otherwise, you should run your parameter search implementation - if you look
        #   through the parameter space manually then write the tested parameter
        #   combinations and model comparison code here.
        # - You can save the trained models and objects with 'self.save'.
        # NOTE: If 'self._evaluate_on_train' is 'True' then you should split the training
        # data into a train and test subsets ('self._train_data', 'self._test_data'). Use
        # the train subset for training and the test subset in the 'evaluation' function.
        # - It is guaranteed that 'evaluate' will be called on the same instance (object)
        #   as 'train' if 'self._evaluate_on_train' is 'True'.
        # - This way you can test your 'evaluate' implementation on independent data.
        # NOTE: Use 'self._feature_processor' to fit and apply feature selection or 
        # transformation.
        data : DataStorage = DataStorage.from_file(data_path)
        if not self._evaluate_on_train:
            self._train_data = data
        else:
            # Split for the 'pipeline' task.
            # - You can create a subset of 'DataStorage' by calling 'data.get_subset' with
            #   an array of indices.
            # - To randomize the selected indices, you can use 'self._rng.permmutation()'
            self._train_data = None
            self._test_data = None
        raise NotImplementedError("Model training implementation is missing!")

    def evaluate(self, data_path : Path) -> None:
        """Implementation of model evaluation."""
        # TODO: Implement your model evaluation code in this function.
        # - This is the function mentioned in the 'Task 6' of the assignment PDF.
        # - You can load models and objects saved in 'train' with 'self.load'.
        # - Do not forget to apply feature preprocessing correctly.
        # NOTE: If 'self._evaluate_on_train' is 'True' then 'data_path' is the training
        # dataset and you should evaluate a subset different from the one used in 'train'
        # to properly validate your solution.
        data : DataStorage = DataStorage.from_file(data_path)
        if not self._evaluate_on_train:
            # Evaluating on the loaded data.
            self._test_data = data
        else:
            # We stored the test subset to 'self._test_data' in the train function.
            pass
        raise NotImplementedError("Model evaluation implementation is missing!")
