import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.preprocessing import Normalizer
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Data preprocessing objects
# --------------------------------------------------

normalizer = Normalizer(norm='l1')
standardizer = StandardScaler()


# --------------------------------------------------
# Load MNIST dataset
# --------------------------------------------------

(x, y), _ = tf.keras.datasets.mnist.load_data()

x = x[:6000]
y = y[:6000]

# Flatten each 28x28 image into a 784-dimensional feature vector
x = x.reshape(x.shape[0], -1)


# --------------------------------------------------
# Train-test split
# --------------------------------------------------

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=40
)


# --------------------------------------------------
# Feature scaling
# --------------------------------------------------
# 1. Normalize each sample using the L1 norm.
# 2. Standardize features to zero mean and unit variance.
# Logistic Regression typically benefits significantly
# from standardized features.

x_train_norm = normalizer.fit_transform(x_train)
x_test_norm = normalizer.transform(x_test)

x_train_std = standardizer.fit_transform(x_train)
x_test_std = standardizer.transform(x_test)


# --------------------------------------------------
# Model definitions
# --------------------------------------------------

kn = KNeighborsClassifier()

dt = DecisionTreeClassifier(
    random_state=40
)

lr = LogisticRegression(
    solver='lbfgs',
    max_iter=5000,
    random_state=40
)

rf = RandomForestClassifier(
    random_state=40
)


# --------------------------------------------------
# Hyperparameter grids
# --------------------------------------------------

kn_params = {
    'n_neighbors': [3, 4],
    'weights': ['uniform', 'distance'],
    'algorithm': ['auto', 'brute']
}

dt_params = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10]
}

lr_params = {
    'C': [0.01, 0.1, 1, 10],
    'solver': ['lbfgs', 'saga']
}

rf_params = {
    'n_estimators': [300, 500],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced', 'balanced_subsample']
}


# --------------------------------------------------
# K-Nearest Neighbors
# --------------------------------------------------

kn_search = GridSearchCV(
    estimator=kn,
    param_grid=kn_params,
    scoring='accuracy',
    n_jobs=-1,
    cv=5,
    refit=True
)

kn_search.fit(x_train_norm, y_train)

print('K-Nearest Neighbors')
print('Best estimator:', kn_search.best_estimator_)

y_pred = kn_search.predict(x_test_norm)

print('Accuracy:', accuracy_score(y_test, y_pred))
print()


# --------------------------------------------------
# Decision Tree
# --------------------------------------------------

dt_search = GridSearchCV(
    estimator=dt,
    param_grid=dt_params,
    scoring='accuracy',
    n_jobs=-1,
    cv=5,
    refit=True
)

dt_search.fit(x_train_norm, y_train)

print('Decision Tree')
print('Best estimator:', dt_search.best_estimator_)

y_pred = dt_search.predict(x_test_norm)

print('Accuracy:', accuracy_score(y_test, y_pred))
print()


# --------------------------------------------------
# Logistic Regression
# --------------------------------------------------
# Uses standardized data because gradient-based
# optimization performs better when features are
# on a comparable scale.

lr_search = GridSearchCV(
    estimator=lr,
    param_grid=lr_params,
    scoring='accuracy',
    n_jobs=-1,
    cv=5,
    refit=True
)

lr_search.fit(x_train_std, y_train)

print('Logistic Regression')
print('Best estimator:', lr_search.best_estimator_)

y_pred = lr_search.predict(x_test_std)

print('Accuracy:', accuracy_score(y_test, y_pred))
print()


# --------------------------------------------------
# Random Forest
# --------------------------------------------------

rf_search = GridSearchCV(
    estimator=rf,
    param_grid=rf_params,
    scoring='accuracy',
    n_jobs=-1,
    cv=5,
    refit=True
)

rf_search.fit(x_train_norm, y_train)

print('Random Forest')
print('Best estimator:', rf_search.best_estimator_)

y_pred = rf_search.predict(x_test_norm)

print('Accuracy:', accuracy_score(y_test, y_pred))