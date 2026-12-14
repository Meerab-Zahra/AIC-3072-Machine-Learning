# #--------Activity 1--------
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import tensorflow as tf
# import keras
# from keras import layers
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler

# # 1. Load data, check shape and class counts
# df = pd.read_csv("diabetes.csv")
# print("Shape:", df.shape)
# print(df["Outcome"].value_counts())

# # 2. In these columns 0 means missing -> replace with the column median
# cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# for c in cols:
#     df[c] = df[c].replace(0, np.nan)      # mark zeros as missing
#     df[c] = df[c].fillna(df[c].median())  # fill with median

# # 3. Split 80/20 (stratify), then scale (fit scaler on training data only)
# X = df.drop("Outcome", axis=1)
# y = df["Outcome"]
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y)

# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# # 4. Network: Dense(16) hidden, 1 output neuron with sigmoid
# def test_activation(activation, seed):
#     tf.keras.utils.set_random_seed(seed)
#     model = keras.Sequential([
#         layers.Input(shape=(X_train.shape[1],)),
#         layers.Dense(16, activation=activation),
#         layers.Dense(1, activation="sigmoid"),
#     ])
#     model.compile(optimizer="adam", loss="binary_crossentropy",
#                   metrics=["accuracy"])
#     model.fit(X_train, y_train, epochs=50, verbose=0)
#     return model.evaluate(X_test, y_test, verbose=0)[1]

# # 5. Try each activation 3 times (3 seeds) and take the average
# activations = ["relu", "tanh", "sigmoid", "leaky_relu"]
# seeds = [1, 2, 3]
# avg_acc = {}
# for name in activations:
#     scores = [test_activation(name, s) for s in seeds]
#     avg_acc[name] = np.mean(scores)
#     print(f"{name:<12} scores: {np.round(scores, 4)}  average: {avg_acc[name]:.4f}")

# # 6. Bar chart of average accuracy
# plt.bar(avg_acc.keys(), avg_acc.values())
# plt.title("Average test accuracy for each activation")
# plt.ylabel("Accuracy")
# plt.ylim(0.5, 1.0)
# plt.show()




# #--------Activity 2--------
# import time
# import random
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import tensorflow as tf
# import keras
# from keras import layers
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# # 1. Load, split features/target, split 80/20 (stratify), scale
# df = pd.read_csv("train.csv")
# X = df.drop("price_range", axis=1)
# y = df["price_range"]
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y)

# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# # 2. Function: build + train a network (4 output neurons, softmax)
# def build_and_train(optimizer, activation, neurons, epochs, data_val=True):
#     tf.keras.utils.set_random_seed(42)
#     model = keras.Sequential([
#         layers.Input(shape=(X_train.shape[1],)),
#         layers.Dense(neurons, activation=activation),
#         layers.Dense(4, activation="softmax"),
#     ])
#     model.compile(optimizer=optimizer,
#                   loss="sparse_categorical_crossentropy",
#                   metrics=["accuracy"])
#     if data_val:
#         h = model.fit(X_train, y_train, epochs=epochs,
#                       validation_split=0.2, verbose=0)
#         return model, h.history["val_accuracy"][-1]   # score on validation data
#     model.fit(X_train, y_train, epochs=epochs, verbose=0)
#     return model, None

# # 3. Search space: 2 x 2 x 2 x 2 = 16 combinations
# param_grid = {
#     "optimizer":  ["adam", "sgd"],
#     "activation": ["relu", "tanh"],
#     "neurons":    [16, 64],
#     "epochs":     [10, 30],
# }
# all_combos = list(itertools.product(*param_grid.values()))
# keys = list(param_grid.keys())
# print("Total combinations:", len(all_combos))

# # 4a. Grid search: try ALL 16
# def run_search(combos):
#     results = []
#     for combo in combos:
#         settings = dict(zip(keys, combo))
#         _, score = build_and_train(**settings)
#         results.append({**settings, "val_accuracy": score})
#     return pd.DataFrame(results).sort_values("val_accuracy", ascending=False)

# t0 = time.time()
# grid_df = run_search(all_combos)
# t_grid = time.time() - t0

# # 4b. Random search: try only 5 random combinations
# random.seed(42)
# t0 = time.time()
# random_df = run_search(random.sample(all_combos, 5))
# t_random = time.time() - t0

# print("\nGRID SEARCH   best val accuracy:", round(grid_df.iloc[0]["val_accuracy"], 4),
#       "| time:", round(t_grid, 1), "s")
# print("RANDOM SEARCH best val accuracy:", round(random_df.iloc[0]["val_accuracy"], 4),
#       "| time:", round(t_random, 1), "s")

# # 5. Best settings in a table (did random search find the same ones?)
# best_table = pd.DataFrame([grid_df.iloc[0], random_df.iloc[0]],
#                           index=["Grid Search", "Random Search"])
# best_table["time (s)"] = [round(t_grid, 1), round(t_random, 1)]
# print("\n", best_table.to_string())

# # 6. Retrain the best (grid) settings and draw the confusion matrix
# best = grid_df.iloc[0]
# model, _ = build_and_train(best["optimizer"], best["activation"],
#                            int(best["neurons"]), int(best["epochs"]),
#                            data_val=False)
# y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
# print("\nTest accuracy of best model:", round(accuracy_score(y_test, y_pred), 4))

# cm = confusion_matrix(y_test, y_pred)
# ConfusionMatrixDisplay(cm, display_labels=[0, 1, 2, 3]).plot(cmap="Blues")
# plt.title("Confusion Matrix (best model)")
# plt.show()




# #--------Activity 3--------
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import tensorflow as tf
# import keras_tuner as kt
# import keras
# from keras import layers
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import (accuracy_score, precision_score, recall_score,
#                              f1_score, roc_auc_score, confusion_matrix,
#                              ConfusionMatrixDisplay)

# tf.keras.utils.set_random_seed(42)

# # 1. Load data and remove duplicate rows
# df = pd.read_csv("heart.csv")
# print("Duplicate rows:", df.duplicated().sum())
# df = df.drop_duplicates()
# print("Shape after removing duplicates:", df.shape)

# # 2. Split 80/20 (stratify) and scale
# X = df.drop("target", axis=1)
# y = df["target"]
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y)

# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# # 3. Hyperband: search neurons (8 to 64), activation and optimizer
# def build_model(hp):
#     model = keras.Sequential([
#         layers.Input(shape=(X_train.shape[1],)),
#         layers.Dense(hp.Int("neurons", 8, 64, step=8),
#                      activation=hp.Choice("activation", ["relu", "tanh"])),
#         layers.Dense(1, activation="sigmoid"),
#     ])
#     model.compile(optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
#                   loss="binary_crossentropy", metrics=["accuracy"])
#     return model

# tuner = kt.Hyperband(build_model, objective="val_accuracy", max_epochs=30,
#                      directory="hb_heart", project_name="heart", overwrite=True)
# tuner.search(X_train, y_train, validation_split=0.2, verbose=0)

# best_hp = tuner.get_best_hyperparameters(1)[0]
# print("Best settings:", best_hp.values)

# # 4. Retrain a fresh model with the best settings
# model = build_model(best_hp)
# model.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=0)

# # 5. Metrics + confusion matrix
# def evaluate(name, y_true, prob):
#     pred = (prob >= 0.5).astype(int)
#     return {"Model": name,
#             "Accuracy":  accuracy_score(y_true, pred),
#             "Precision": precision_score(y_true, pred),
#             "Recall":    recall_score(y_true, pred),
#             "F1":        f1_score(y_true, pred),
#             "ROC-AUC":   roc_auc_score(y_true, prob)}

# nn_prob = model.predict(X_test, verbose=0).ravel()
# nn_result = evaluate("Neural Network (Hyperband)", y_test, nn_prob)

# ConfusionMatrixDisplay(confusion_matrix(y_test, (nn_prob >= 0.5).astype(int)),
#                        display_labels=["No disease", "Disease"]).plot(cmap="Blues")
# plt.title("Neural Network Confusion Matrix")
# plt.show()

# # 6. Compare with Random Forest on the same split
# rf = RandomForestClassifier(random_state=42)
# rf.fit(X_train, y_train)
# rf_prob = rf.predict_proba(X_test)[:, 1]
# rf_result = evaluate("Random Forest", y_test, rf_prob)

# print(pd.DataFrame([nn_result, rf_result]).round(4).to_string(index=False))


# 1. Import libraries and fix the random seed
import numpy as np
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from keras.datasets import imdb
from keras.models import Sequential
from keras.layers import Input, Embedding, SimpleRNN, GRU, LSTM, Dense, Dropout
from keras.utils import pad_sequences
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

 
tf.keras.utils.set_random_seed(42)   # same results every run

# 2. Load the IMDB data (25,000 train + 25,000 test reviews)
vocab_size = 10000
max_length = 200
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
 
# 3. Pad or cut every review to 200 tokens, then hold out validation data
X_train = pad_sequences(X_train, maxlen=max_length, padding='post')
X_test = pad_sequences(X_test, maxlen=max_length, padding='post')
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

# 4. One function builds any of the three models
def build_model(model_type):
    model = Sequential()
    model.add(Input(shape=(max_length,), dtype='int32'))
    model.add(Embedding(vocab_size, 64, mask_zero=True))
    if model_type == "SimpleRNN":
        model.add(SimpleRNN(64)) #64 recurrent units 
    elif model_type == "GRU":
        model.add(GRU(64))
    elif model_type == "LSTM":
        model.add(LSTM(64))
    else:
        raise ValueError("Unknown model type")
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 5. Train each model on its own and test it on the unseen test set
models = {}
histories = {}
results = []
for name in ["SimpleRNN", "GRU", "LSTM"]:
    print("\nTraining:", name)
    model = build_model(name)
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    history = model.fit(X_train, y_train, epochs=15, batch_size=64,
                        validation_data=(X_val, y_val), callbacks=[early_stop], verbose=1)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    models[name] = model
    histories[name] = history
    results.append({"Model": name, "Test Loss": loss, "Test Accuracy (%)": accuracy * 100})

# 6. Compare the models
results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))
plt.bar(results_df['Model'], results_df['Test Accuracy (%)'])
plt.title('SimpleRNN vs GRU vs LSTM')
plt.ylabel('Test Accuracy (%)')
plt.ylim(0, 100)
plt.show()
 
# 7. Training and validation curves for each model
for name, history in histories.items():
    for metric in ['accuracy', 'loss']:
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], label='Training')
        plt.plot(history.history['val_' + metric], label='Validation')
        plt.title(name + ' ' + metric.capitalize())
        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.show()

# 8. Precision, recall, F1 and confusion matrix for each model
for name, model in models.items():
    y_pred = (model.predict(X_test, verbose=0) >= 0.5).astype(int).ravel()
    print("\nClassification Report:", name)
    print(classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=['Negative', 'Positive'], zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
    plt.title(name + ' Confusion Matrix')
    plt.xlabel('Predicted Sentiment')
    plt.ylabel('Actual Sentiment')
    plt.show()

# 9. Turn new text into word numbers and predict
word_index = imdb.get_word_index()
def predict_sentiment(text, model):
    words = tf.keras.preprocessing.text.text_to_word_sequence(text)
    sequence = [1]                                  # 1 = start token
    for word in words:
        index = word_index.get(word, 0) + 3
        if index >= vocab_size or word not in word_index:
            index = 2                               # 2 = unknown word
        sequence.append(index)
    padded = pad_sequences([sequence], maxlen=max_length, padding='post')
    prediction = model.predict(padded, verbose=0)[0][0]
    return 'Positive' if prediction >= 0.5 else 'Negative'

sentences = [
    'This movie was amazing and I really enjoyed it',
    'This was a terrible movie and a waste of time',
    'The acting was excellent and the story was beautiful',
    'I hated this movie it was boring and disappointing'
]
for text in sentences:
    print('\nReview:', text)
    for name, model in models.items():
        print(name, ':', predict_sentiment(text, model))
 
text = "I really enjoyed this movie"
for name, model in models.items():
    print(name, ':', predict_sentiment(text, model))
