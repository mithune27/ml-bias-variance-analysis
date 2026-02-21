# main.py

from src.data_preprocessing import load_and_preprocess_data
from src.models import get_models
from src.evaluation import evaluate_models
from src.experiments import run_experiments

def main():

    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data("data/adult.csv")

    models = get_models()

    evaluate_models(models, X_train, X_test, y_train, y_test, feature_names)

    run_experiments(models, X_train, y_train)

    print("Project executed successfully. Check the results folder.")

if __name__ == "__main__":
    main()