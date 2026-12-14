#--------Activation Functions--------
import tensorflow as tf
import keras
from keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
 
tf.keras.utils.set_random_seed(42)   # same results every run
 
# 1. Load the data and split it (80% train, 20% test)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
 
# 2. Scale the features (learn the scaling from training data only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. One function: build, train and test a network for a given activation
def test_activation(activation):
    model = keras.Sequential([
        layers.Input(shape=(4,)),                  # 4 flower measurements
        layers.Dense(64, activation=activation),   # hidden layer
        layers.Dense(3, activation="softmax"),     # output: 3 flower types
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=50, verbose=0)
    return model.evaluate(X_test, y_test, verbose=0)[1]
 
# 4. Try every activation function
activations = ["tanh", "sigmoid", "relu", "leaky_relu", "linear"]
print("=== Iris: accuracy for each hidden-layer activation ===")
for name in activations:
    tf.keras.utils.set_random_seed(42)
    print(f"{name:<12} -> {test_activation(name):.4f}")


#--------Hyperparameter Search--------
import time
import keras
import keras_tuner as kt
from keras import layers
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scikeras.wrappers import KerasClassifier

# 1. Load the Wine data (178 wines, 13 features, 3 classes) and split it
wine = load_wine()
X = wine.data
y = wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Scale the features (learn the scaling from training data only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 3. The search space: every value we are willing to try
param_grid = {
    "model__optimizer":  ["adam", "sgd"],
    "model__activation": ["relu", "tanh"],
    "model__neurons":    [8, 32],
    "epochs":            [10, 30]
}
# 2 x 2 x 2 x 2 = 16 combinations ("model__" sends the value to create_model)

# 4. One network function: scikit-learn calls it with each setting
def create_model(optimizer="adam", activation="relu", neurons=8):
    model = keras.Sequential([
        layers.Input(shape=(13,)),
        layers.Dense(neurons, activation=activation),
        layers.Dense(3, activation="softmax")
    ])
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# Wrap it so scikit-learn can search over it
model = KerasClassifier(model=create_model, verbose=0)

# 5. Grid search: try ALL 16 combinations (with 3-fold cross-validation)
print("\nGRID SEARCH")
t0 = time.time()
grid = GridSearchCV(
    model, param_grid, cv=3, scoring="accuracy", n_jobs=1
)
grid.fit(X_train, y_train)
t_grid = time.time() - t0
grid_acc = grid.best_estimator_.score(X_test, y_test)

print("Combinations:", len(grid.cv_results_["params"]))
print("Best CV Accuracy:", round(grid.best_score_, 4))
print("Best Settings:", grid.best_params_)
print("Test Accuracy:", round(grid_acc, 4))
print("Time:", round(t_grid, 2), "seconds")

# 6. Random search: try only 5 random combinations
print("\n RANDOM SEARCH ")
t0 = time.time()
random_search = RandomizedSearchCV(
    model, param_grid, n_iter=5, cv=3,
    scoring="accuracy", random_state=42, n_jobs=1
)
random_search.fit(X_train, y_train)
t_random = time.time() - t0
random_acc = random_search.best_estimator_.score(X_test, y_test)

print("Combinations:", len(random_search.cv_results_["params"]))
print("Best CV Accuracy:", round(random_search.best_score_, 4))
print("Best Settings:", random_search.best_params_)
print("Test Accuracy:", round(random_acc, 4))
print("Time:", round(t_random, 2), "seconds")

# 7. Hyperband with keras-tuner (pip install keras-tuner)
print("\n HYPERBAND ")

def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(13,)),
        layers.Dense(
            hp.Choice("neurons", [8, 32]),
            activation=hp.Choice("activation", ["relu", "tanh"])
        ),
        layers.Dense(3, activation="softmax")
    ])
    model.compile(
        optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

t0 = time.time()
tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=30,
    directory="hb_dir",
    project_name="wine",
    overwrite=True
)
tuner.search(X_train, y_train, validation_split=0.2, verbose=0)
best_model = tuner.get_best_models(1)[0]
hb_acc = best_model.evaluate(X_test, y_test, verbose=0)[1]
t_hb = time.time() - t0

print("Best Settings:", tuner.get_best_hyperparameters(1)[0].values)
print("Test Accuracy:", round(hb_acc, 4))
print("Time:", round(t_hb, 2), "seconds")

# 8. Final comparison
print("\n FINAL COMPARISON ")
print("Grid Search   :", round(grid_acc, 4), "| Time:", round(t_grid, 2))
print("Random Search :", round(random_acc, 4), "| Time:", round(t_random, 2))
print("Hyperband     :", round(hb_acc, 4), "| Time:", round(t_hb, 2))








