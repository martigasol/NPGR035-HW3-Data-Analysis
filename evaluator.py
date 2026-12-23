
import argparse
from pathlib import Path
import numpy as np
import hw3

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="feature", type=str,
    choices=["feature", "cluster", "train", "evaluate", "pipeline"],
    help="The chosen task."
)
parser.add_argument(
    "--train_data", default="segmentation_data.mat", type=str, help="The training data file path."
)
parser.add_argument(
    "--test_data", default=None, type=str, help="The testing data file path."
)
parser.add_argument(
    "--train_search", default=False, action="store_true",
    help="Runs the train search for best parameters."
)
parser.add_argument(
    "--seed", default=42, type=int, help="Seed for RNG."
)

def main(args : argparse.Namespace) -> None:
    print("Running the data analysis of image segmentation.")
    print("- Training data: {}".format(args.train_data))
    print("- Testing data:  {}".format(args.test_data))

    rng = np.random.RandomState(args.seed)
    match args.task:
        case "feature":
            print("Running the feature analysis.")
            feature_analyzer = hw3.FeatureAnalysis(rng, args)
            feature_analyzer.analyze(Path(args.train_data))
        case "cluster":
            print("Running the cluster analysis.")
            cluster_analyzer = hw3.ClusterAnalysis(rng, args)
            cluster_analyzer.analyze(Path(args.train_data))
        case "train":
            info = "SEARCH" if args.train_search else "BEST PARAMETERS"
            print(f"Training the selected models on training data ({info}).")
            model_analyzer = hw3.ModelAnalysis(rng, args, False)
            model_analyzer.train(Path(args.train_data), args.train_search)
        case "evaluate":
            print("Evaluating the selected models on testing data.")
            model_analyzer = hw3.ModelAnalysis(rng, args, False)
            model_analyzer.evaluate(Path(args.test_data))
        case "pipeline":
            print((
                "Running the train-data-based pipeline (both training and evaluation "
                "on split training data)."
            ))
            model_analyzer = hw3.ModelAnalysis(rng, args, True)
            model_analyzer.train(Path(args.train_data), args.train_search)
            model_analyzer.evaluate(Path(args.train_data))
        case _:
            raise ValueError("Unknown task in HW3 evaluation.")

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
