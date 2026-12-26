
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
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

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
        self._selected_indices = None
        self._scaler = None
        self._pca = None

    def fit(self, data : DataStorage) -> None:
        """Implementation of feature selection/transformation fitting."""
        # Remove constant features
        self._selected_indices = np.std(data.features, axis=0) > 0

        selected_data = data.features[:, self._selected_indices]

        # Standardize features
        self._scaler = StandardScaler()
        scaled_data = self._scaler.fit_transform(selected_data)

        # Apply PCA with 10 components
        self._pca = PCA(n_components=10)
        self._pca.fit(scaled_data)


    def transform(self, data : DataStorage) -> np.ndarray:
        """Application of feature selection/transformation."""
        # NOTE: Do not forget to apply your final feature selection/transformation on
        # the data before both training and testing.
        selected_data = data.features[:, self._selected_indices]

        scaled_data = self._scaler.transform(selected_data)

        transformed_data = self._pca.transform(scaled_data)

        return transformed_data

    def analyze(self, train_data_path : Path) -> None:
        """Implementation of feature analysis."""
        # TODO: You should implement your feature analysis and visualisation here.
        # - This method is only for finding an appropriate feature selection or
        #   transformation, its parameters, and its visualisation.
        data = DataStorage.from_file(train_data_path)

        # Remove constant features
        non_constant = np.std(data.features, axis=0) > 0
        X = data.features[:, non_constant]
        y = data.labels

        # Recover feature names
        feature_names = []
        for name in np.asarray(data.feature_names).ravel():
            name = np.asarray(name).squeeze()

            if name.ndim == 0:
                feature_names.append(str(name.item()))
            else:
                feature_names.append(
                    "".join(str(x) for x in name.ravel())
                )

        selected_names = [
            name for name, keep in zip(feature_names, non_constant)
            if keep
        ]

        print("\nFEATURE ANALYSIS - THREE EXPERIMENTS")
        print("------------------------------------")
        print("Original features:", data.feature_count)
        print("Non-constant features:", X.shape[1])

        # --------------------------------------------------
        # Experiment A: PCA on all features
        # --------------------------------------------------

        scaler_a = StandardScaler()
        X_scaled_a = scaler_a.fit_transform(X)

        pca_a = PCA(n_components=0.95, svd_solver="full")
        X_a = pca_a.fit_transform(X_scaled_a)

        print("\nEXPERIMENT A - PCA")
        print("Components:", X_a.shape[1])
        print(
            "Explained variance:",
            f"{np.sum(pca_a.explained_variance_ratio_) * 100:.2f}%"
        )

        # --------------------------------------------------
        # Experiment B: ANOVA feature selection
        # --------------------------------------------------

        selector = SelectKBest(score_func=f_classif, k=10)
        X_b = selector.fit_transform(X, y)

        selected_indices = selector.get_support(indices=True)

        selected_features = [
            selected_names[i] for i in selected_indices
        ]

        print("\nEXPERIMENT B - ANOVA TOP 10")
        print("Selected features:", X_b.shape[1])

        for name in selected_features:
            print("-", name)

        # --------------------------------------------------
        # Experiment C: ANOVA + PCA
        # --------------------------------------------------

        scaler_c = StandardScaler()
        X_scaled_c = scaler_c.fit_transform(X_b)

        pca_c = PCA(n_components=0.95, svd_solver="full")
        X_c = pca_c.fit_transform(X_scaled_c)

        print("\nEXPERIMENT C - ANOVA + PCA")
        print("Selected features:", X_b.shape[1])
        print("PCA components:", X_c.shape[1])
        print(
            "Explained variance:",
            f"{np.sum(pca_c.explained_variance_ratio_) * 100:.2f}%"
        )

        # --------------------------------------------------
        # Dimensionality comparison
        # --------------------------------------------------

        print("\nFINAL COMPARISON")
        print("----------------")
        print("Experiment A - PCA:", X_a.shape[1], "dimensions")
        print("Experiment B - ANOVA:", X_b.shape[1], "dimensions")
        print("Experiment C - ANOVA + PCA:", X_c.shape[1], "dimensions")

        # Plot dimensionality comparison
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)

        methods = ["Original", "A - PCA", "B - ANOVA", "C - ANOVA + PCA"]
        dimensions = [
            data.feature_count,
            X_a.shape[1],
            X_b.shape[1],
            X_c.shape[1]
        ]

        plt.figure(figsize=(9, 5))
        plt.bar(methods, dimensions)
        plt.ylabel("Number of dimensions")
        plt.title("Feature Selection and Dimensionality Reduction")
        plt.tight_layout()
        plt.savefig(
            results_dir / "dimensionality_comparison.png",
            dpi=200
        )
        plt.show()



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
        data : DataStorage = DataStorage.from_file(data_path)
        if self._evaluate_on_train:
            all_indices = np.arange(data.data_count)
            train_indices, test_indices = train_test_split(
                all_indices,
                test_size=0.2,
                stratify=data.labels,
                random_state=self._rng
            )
            self._train_data = data.get_subset(train_indices)
            self._test_data = data.get_subset(test_indices)
        else:
            self._train_data = data

        # These are the best values from the search grids below on the full
        # segmentation dataset. The pipeline task searches again on its train split.
        best_parameters = {
            ("PCA", "KNN"): {
                "n_neighbors": 3,
                "weights": "distance",
                "metric": "euclidean"
            },
            ("PCA", "SVM"): {
                "C": 10,
                "kernel": "rbf",
                "gamma": "auto"
            },
            ("PCA", "Random Forest"): {
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_split": 2
            },
            ("ANOVA", "KNN"): {
                "n_neighbors": 5,
                "weights": "distance",
                "metric": "manhattan"
            },
            ("ANOVA", "SVM"): {
                "C": 1,
                "kernel": "linear"
            },
            ("ANOVA", "Random Forest"): {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 5
            },
            ("ANOVA + PCA", "KNN"): {
                "n_neighbors": 3,
                "weights": "uniform",
                "metric": "euclidean"
            },
            ("ANOVA + PCA", "SVM"): {
                "C": 10,
                "kernel": "rbf",
                "gamma": "auto"
            },
            ("ANOVA + PCA", "Random Forest"): {
                "n_estimators": 100,
                "max_depth": 20,
                "min_samples_split": 5
            }
        }

        classifier_settings = {
            "KNN": {
                "parameters": {
                    "classifier__n_neighbors": [3, 5, 7],
                    "classifier__weights": ["uniform", "distance"],
                    "classifier__metric": ["euclidean", "manhattan"]
                }
            },
            "SVM": {
                "parameters": [
                    {
                        "classifier__kernel": ["linear"],
                        "classifier__C": [0.1, 1, 10]
                    },
                    {
                        "classifier__kernel": ["rbf"],
                        "classifier__C": [0.1, 1, 10],
                        "classifier__gamma": ["scale", "auto"]
                    }
                ]
            },
            "Random Forest": {
                "parameters": {
                    "classifier__n_estimators": [100, 200],
                    "classifier__max_depth": [None, 20],
                    "classifier__min_samples_split": [2, 5]
                }
            }
        }

        representations = ["PCA", "ANOVA", "ANOVA + PCA"]
        random_seed = int(self._rng.randint(0, 2**31 - 1))
        cross_validation = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=random_seed
        )

        trained_models = {}
        search_results = []
        best_result = None

        # For the pipeline, search only the training subset so the held-out test
        # subset cannot affect parameter selection.
        run_search = search or self._evaluate_on_train

        for representation in representations:
            for classifier_name, settings in classifier_settings.items():
                if representation == "PCA":
                    preprocessing_steps = [
                        ("remove_constant", VarianceThreshold()),
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=10))
                    ]
                elif representation == "ANOVA":
                    preprocessing_steps = [
                        ("remove_constant", VarianceThreshold()),
                        ("select_features", SelectKBest(score_func=f_classif, k=10))
                    ]
                else:
                    preprocessing_steps = [
                        ("remove_constant", VarianceThreshold()),
                        ("select_features", SelectKBest(score_func=f_classif, k=10)),
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=3))
                    ]

                if classifier_name == "KNN":
                    model = KNeighborsClassifier()
                elif classifier_name == "SVM":
                    model = SVC()
                else:
                    model = RandomForestClassifier(random_state=random_seed)

                pipeline = Pipeline(
                    preprocessing_steps + [("classifier", model)]
                )
                model_key = (representation, classifier_name)

                if run_search:
                    grid_search = GridSearchCV(
                        pipeline,
                        settings["parameters"],
                        scoring="accuracy",
                        cv=cross_validation,
                        n_jobs=-1,
                        refit=True
                    )
                    grid_search.fit(
                        self._train_data.features,
                        self._train_data.labels
                    )
                    trained_models[model_key] = grid_search.best_estimator_
                    result = {
                        "representation": representation,
                        "classifier": classifier_name,
                        "accuracy": grid_search.best_score_,
                        "parameters": grid_search.best_params_
                    }
                    search_results.append(result)
                    if best_result is None or result["accuracy"] > best_result["accuracy"]:
                        best_result = result
                else:
                    model_parameters = best_parameters[model_key]
                    pipeline.set_params(**{
                        "classifier__" + name: value
                        for name, value in model_parameters.items()
                    })
                    pipeline.fit(
                        self._train_data.features,
                        self._train_data.labels
                    )
                    trained_models[model_key] = pipeline

        if run_search:
            print("\nCLASSIFICATION GRID SEARCH (5-FOLD STRATIFIED CV)")
            print("Representation | Classifier | Mean accuracy | Best parameters")
            print("---------------------------------------------------------------")
            for result in search_results:
                parameters = {}
                for name, value in result["parameters"].items():
                    parameters[name.replace("classifier__", "")] = value
                print(
                    f"{result['representation']} | {result['classifier']} | "
                    f"{result['accuracy']:.4f} | {parameters}"
                )
            print(
                "Best combination: "
                f"{best_result['representation']} + {best_result['classifier']} "
                f"(accuracy={best_result['accuracy']:.4f})"
            )

        self._trained_models = trained_models
        self._search_results = search_results
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        self.save(results_dir / "classification_models.xz", trained_models)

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
