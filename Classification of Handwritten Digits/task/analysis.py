import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.preprocessing import Normalizer
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score


# ==================================================
# Data Loading
# ==================================================

def load_mnist():
    """
    Load MNIST and flatten images.
    """
    (x, y), _ = tf.keras.datasets.mnist.load_data()

    x = x.reshape(x.shape[0], -1)

    return train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=40
    )


# ==================================================
# Data Preprocessing
# ==================================================

def preprocess_data(x_train, x_test):
    """
    Create normalized and standardized versions
    of the dataset.
    """

    normalizer = Normalizer(norm="l1")
    standardizer = StandardScaler()

    # Normalized data
    x_train_norm = normalizer.fit_transform(x_train)
    x_test_norm = normalizer.transform(x_test)

    # Standardized data
    x_train_std = standardizer.fit_transform(x_train)
    x_test_std = standardizer.transform(x_test)

    return {
        "raw": (x_train, x_test),
        "normalized": (x_train_norm, x_test_norm),
        "standardized": (x_train_std, x_test_std)
    }


# ==================================================
# Hyperparameter Grids
# ==================================================

def get_param_grids():
    """
    Return hyperparameter grids for all models.
    """

    return {

        "KNN": {
            "n_neighbors": [3, 4],
            "weights": ["uniform", "distance"],
            "algorithm": ["auto", "brute"]
        },

        "Decision Tree": {
            "criterion": ["gini", "entropy"],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10]
        },

        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["lbfgs", "saga"],
            "max_iter": 5000
        },

        "Random Forest": {
            "n_estimators": [300, 500],
            "max_features": ["sqrt", "log2"],
            "class_weight": [
                "balanced",
                "balanced_subsample"
            ]
        },

        "Gaussian NB": {
            "var_smoothing": [
                1e-12,
                1e-9,
                1e-6,
                1e-3
            ]
        }
    }


# ==================================================
# Model Evaluation
# ==================================================

def evaluate_model(
    name,
    estimator,
    param_grid,
    X_train,
    X_test,
    y_train,
    y_test,
    cv=5
):
    """
    Tune hyperparameters using GridSearchCV,
    evaluate on test data,
    and return the test accuracy.
    """

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    y_pred = search.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("=" * 60)
    print(name)
    print("=" * 60)
    print("Best estimator:")
    print(search.best_estimator_)
    print(f"\nBest CV score : {search.best_score_:.4f}")
    print(f"Test accuracy : {accuracy:.4f}")
    print()

    return accuracy


# ==================================================
# Main Program
# ==================================================

def main():

    # Load data
    x_train, x_test, y_train, y_test = load_mnist()

    # Create preprocessed datasets
    datasets = preprocess_data(
        x_train,
        x_test
    )

    # Parameter grids
    param_grids = get_param_grids()

    # Models and preprocessing strategy
    experiments = [

        (
            "KNN",
            KNeighborsClassifier(),
            param_grids["KNN"],
            "normalized"
        ),

        (
            "Decision Tree",
            DecisionTreeClassifier(
                random_state=40
            ),
            param_grids["Decision Tree"],
            "raw"
        ),

        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                random_state=40
            ),
            param_grids["Logistic Regression"],
            "standardized"
        ),

        (
            "Random Forest",
            RandomForestClassifier(
                random_state=40
            ),
            param_grids["Random Forest"],
            "raw"
        ),

        (
            "Gaussian NB",
            GaussianNB(),
            param_grids["Gaussian NB"],
            "raw"
        )
    ]

    results = {}

    for (
        name,
        model,
        params,
        dataset_name
    ) in experiments:

        X_train, X_test = datasets[
            dataset_name
        ]

        accuracy = evaluate_model(
            name=name,
            estimator=model,
            param_grid=params,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test
        )

        results[name] = accuracy

    # ==============================================
    # Ranking
    # ==============================================

    print("\nMODEL RANKING")
    print("=" * 60)

    ranked_results = sorted(
        results.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for rank, (name, score) in enumerate(
        ranked_results,
        start=1
    ):
        print(
            f"{rank}. "
            f"{name:<20} "
            f"{score:.4f}"
        )

    print("\nBest model:")
    print(
        f"{ranked_results[0][0]} "
        f"({ranked_results[0][1]:.4f})"
    )


if __name__ == "__main__":
    main()
