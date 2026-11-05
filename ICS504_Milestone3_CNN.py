# ICS 504 - Milestone 3 (CNN and Transfer Learning)
#
# Mohammed Almazyad - 201761130
# Meshal Aldajani - 201935830
#
# We use the same data and the same split as milestone 2 (Muharaf, lines with 20 characters or less).
# The model predicts the text character by character: 20 positions and each position is a softmax
# over all the characters. Augmentation is only used during training (Keras random layers are
# turned off in evaluate/predict). We choose everything with the validation set and we use
# the test set only at the end.

# %%
import os
os.environ["KERAS_BACKEND"] = "torch"

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import keras
from keras import layers
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

keras.utils.set_random_seed(42)

MAX_LEN = 20
IMG_H = 32
IMG_W = 128
EPOCHS = 30
BATCH = 64

os.makedirs("logs", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

print(keras.backend.backend())
print(torch.cuda.is_available())


# %% [markdown]
# ## Data (same as milestone 2)

# %%
def clean_text(text):
    # remove tashkeel and extra spaces
    if text is None:
        return ""
    text = re.sub("[ً-ْـ]", "", text)
    return " ".join(text.split())


def get_class(text):
    # 4 classes by the length of the line (we use it for stratify)
    if len(text) <= 5:
        return 0
    elif len(text) <= 10:
        return 1
    elif len(text) <= 15:
        return 2
    else:
        return 3


def load_data(dataset, split):
    # take only the lines that have 20 characters or less
    images = []
    texts = []
    for row in dataset[split]:
        text = clean_text(row["text"])
        if len(text) > 0 and len(text) <= MAX_LEN:
            images.append(row["image"])
            texts.append(text)
    return images, texts


def preprocess_images(images):
    # this time we keep the image 2D (32 x 128 x 1) because the CNN needs it
    X = []
    for img in images:
        img = img.convert("L")
        img = img.resize((IMG_W, IMG_H))
        X.append(np.array(img))
    X = np.array(X) / 255.0
    X = 1 - X                       # text = 1 and background = 0
    X = X.reshape(len(X), IMG_H, IMG_W, 1)
    return X.astype("float32")


def encode_labels(texts, char_to_id):
    # every character -> number, 0 is padding
    Y = np.zeros((len(texts), MAX_LEN), dtype=int)
    for i in range(len(texts)):
        for j in range(len(texts[i])):
            if texts[i][j] in char_to_id:
                Y[i][j] = char_to_id[texts[i][j]]
    Y = keras.utils.to_categorical(Y, len(char_to_id) + 1)
    return Y.astype("float32")


def data_pipeline():
    dataset = load_dataset("aamijar/muharaf-public")

    train_images, train_texts = load_data(dataset, "train")
    val_images, val_texts = load_data(dataset, "validation")
    test_images, test_texts = load_data(dataset, "test")

    # same as milestone 2: muharaf validation goes to train and we make our own validation
    train_images = train_images + val_images
    train_texts = train_texts + val_texts

    chars = sorted(set("".join(train_texts)))
    char_to_id = {}
    for i in range(len(chars)):
        char_to_id[chars[i]] = i + 1

    X = preprocess_images(train_images)
    Y = encode_labels(train_texts, char_to_id)
    X_test = preprocess_images(test_images)
    Y_test = encode_labels(test_texts, char_to_id)
    classes = [get_class(t) for t in train_texts]

    # same split as milestone 2 (80/20, stratify, random_state 42)
    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=0.2, stratify=classes, random_state=42)

    print("train:", X_train.shape, Y_train.shape)
    print("val:", X_val.shape, Y_val.shape)
    print("test:", X_test.shape, Y_test.shape)
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, chars


X_train, Y_train, X_val, Y_val, X_test, Y_test, chars = data_pipeline()
num_classes = len(chars) + 1
print("number of classes:", num_classes)


# CER from milestone 2
def ids_to_text(ids):
    text = ""
    for i in ids:
        if i != 0:
            text = text + chars[i - 1]
    return text


def edit_distance(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1))
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cost = 0
            else:
                cost = 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(a)][len(b)]


def cer_from_ids(pred, true):
    errors = 0
    total = 0
    for i in range(len(true)):
        errors = errors + edit_distance(ids_to_text(pred[i]), ids_to_text(true[i]))
        total = total + len(ids_to_text(true[i]))
    return errors / total


def get_cer(model, X, Y):
    pred = model.predict(X, verbose=0).argmax(axis=2)
    true = Y.argmax(axis=2)
    return cer_from_ids(pred, true)


# %% [markdown]
# # Part 1: CNN from scratch
# ## 1.1 Preprocessing
#
# The images are grayscale, resized to 32 x 128, divided by 255 and inverted (text = 1).
# Then we do mean subtraction and divide by the std. The mean and std are calculated from the
# training images only, so no information comes from validation or test. We put them in a
# Normalization layer inside the model, so the same values are used for train, val and test.

# %%
pixel_mean = X_train.mean()
pixel_std = X_train.std()
print("train pixel mean:", pixel_mean)
print("train pixel std:", pixel_std)

x = (X_train[:100] - pixel_mean) / pixel_std
print("after normalization: mean =", round(float(x.mean()), 3), " std =", round(float(x.std()), 3))


# %% [markdown]
# ## 1.2 Data augmentation
#
# We use small changes that do not change the text:
# - small rotation (about 3 degrees), like a line that is not straight on the page
# - small shift up/down and left/right
# - small zoom
# - contrast change, like old paper with different ink
#
# We do not use flip, because a flipped Arabic line is not the same text.
# The augmentation is the first part of the model, so it is applied to all training batches
# (new random version every epoch) and it is off during validation and test.

# %%
def make_augmentation():
    return keras.Sequential([
        layers.RandomRotation(0.01, fill_mode="constant", fill_value=0.0),
        layers.RandomTranslation(0.1, 0.05, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
        layers.RandomContrast(0.3),
    ], name="augmentation")


augment = make_augmentation()

# 5 original samples, each with 2 augmented versions
plt.figure(figsize=(12, 6))
for i in range(5):
    img = X_train[i:i + 1]
    aug1 = keras.ops.convert_to_numpy(augment(img, training=True))
    aug2 = keras.ops.convert_to_numpy(augment(img, training=True))

    plt.subplot(5, 3, i * 3 + 1)
    plt.imshow(1 - img[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
    plt.title("original " + str(i + 1))
    plt.axis("off")

    plt.subplot(5, 3, i * 3 + 2)
    plt.imshow(1 - aug1[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
    plt.title("augmented 1")
    plt.axis("off")

    plt.subplot(5, 3, i * 3 + 3)
    plt.imshow(1 - aug2[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
    plt.title("augmented 2")
    plt.axis("off")
plt.tight_layout()
plt.savefig("augmentation_samples.png")
plt.show()


# %% [markdown]
# ## 1.3 CNN model
#
# 5 convolution layers with relu, max pooling for downsampling, then the classifier head
# (dense + dropout + output). The output is 20 positions x number of characters with softmax,
# same as the MLP. Filters start small and get bigger after each pooling.

# %%
def build_cnn(filters=32, dropout=0.3):
    inputs = keras.Input(shape=(IMG_H, IMG_W, 1))
    x = make_augmentation()(inputs)
    x = layers.Normalization(mean=pixel_mean, variance=pixel_std ** 2)(x)

    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)                      # 16 x 64

    x = layers.Conv2D(filters * 2, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters * 2, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)                      # 8 x 32

    x = layers.Conv2D(filters * 4, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)                      # 4 x 16

    # classifier head
    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(MAX_LEN * num_classes)(x)
    x = layers.Reshape((MAX_LEN, num_classes))(x)
    outputs = layers.Softmax()(x)
    return keras.Model(inputs, outputs, name="cnn")


cnn = build_cnn()
cnn.summary()

# drawing of the architecture with output shapes and trainable parameters (needs pydot + graphviz)
try:
    keras.utils.plot_model(cnn, "cnn_architecture.png", show_shapes=True,
                           show_layer_names=True, show_trainable=True)
    print("saved cnn_architecture.png")
except Exception as e:
    print("could not draw the model (install pydot and graphviz):", e)

trainable = sum(np.prod(w.shape) for w in cnn.trainable_weights)
print("trainable parameters:", trainable)


# %% [markdown]
# ## 1.4 Hyperparameter tuning
#
# We use label smoothing + Adam because it was the best in milestone 2.
# We change 3 hyperparameters: learning rate, dropout and number of filters.
# Each setting is trained for 30 epochs and we record the best validation accuracy.

# %%
def compile_model(model, lr):
    model.compile(loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  optimizer=keras.optimizers.Adam(learning_rate=lr),
                  metrics=["accuracy"])


settings = [
    {"lr": 0.001, "dropout": 0.3, "filters": 32},
    {"lr": 0.001, "dropout": 0.5, "filters": 32},
    {"lr": 0.0005, "dropout": 0.3, "filters": 64},
    {"lr": 0.0001, "dropout": 0.5, "filters": 64},
]

tuning_results = []
for s in settings:
    keras.utils.set_random_seed(42)
    model = build_cnn(s["filters"], s["dropout"])
    compile_model(model, s["lr"])
    h = model.fit(X_train, Y_train, validation_data=(X_val, Y_val),
                  epochs=EPOCHS, batch_size=BATCH, verbose=0)
    best_epoch = int(np.argmax(h.history["val_accuracy"]))
    best_val = h.history["val_accuracy"][best_epoch]
    print(s, "-> best val acc:", round(best_val, 4), "at epoch", best_epoch + 1)
    tuning_results.append([s["lr"], s["dropout"], s["filters"], best_val, best_epoch + 1])

tuning_table = pd.DataFrame(tuning_results,
                            columns=["learning rate", "dropout", "filters", "best val acc", "best epoch"])
tuning_table.to_csv("logs/cnn_tuning.csv", index=False)
print(tuning_table)

best = tuning_table["best val acc"].idxmax()
best_lr = tuning_table["learning rate"][best]
best_dropout = tuning_table["dropout"][best]
best_filters = int(tuning_table["filters"][best])
print("best setting: lr =", best_lr, "dropout =", best_dropout, "filters =", best_filters)


# %% [markdown]
# ## 1.5 Early stopping and 1.6 model saving
#
# We train the best setting 3 times with early stopping, and each time early stopping watches
# a different value: training accuracy, validation accuracy and validation loss.
# Patience is 5 and the weights of the best epoch are restored.
# For every run we save the log of all epochs (CSVLogger) and the best checkpoint (ModelCheckpoint).
# We choose the run with the best validation accuracy and only this one is tested on the test set.

# %%
monitors = ["accuracy", "val_accuracy", "val_loss"]

es_results = []
es_models = {}
es_histories = {}
for m in monitors:
    keras.utils.set_random_seed(42)
    model = build_cnn(best_filters, best_dropout)
    compile_model(model, best_lr)

    early = keras.callbacks.EarlyStopping(monitor=m, patience=5, restore_best_weights=True)
    checkpoint = keras.callbacks.ModelCheckpoint("checkpoints/cnn_es_" + m + ".keras",
                                                 monitor=m, save_best_only=True)
    logger = keras.callbacks.CSVLogger("logs/cnn_es_" + m + ".csv")

    h = model.fit(X_train, Y_train, validation_data=(X_val, Y_val), epochs=60,
                  batch_size=BATCH, callbacks=[early, checkpoint, logger], verbose=0)

    train_loss, train_acc = model.evaluate(X_train, Y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, Y_val, verbose=0)
    val_cer = get_cer(model, X_val, Y_val)
    print("monitor", m, "-> stopped after", len(h.history["loss"]), "epochs, val acc:", round(val_acc, 4))

    es_results.append([m, len(h.history["loss"]), train_acc, val_acc, val_loss, val_cer])
    es_models[m] = model
    es_histories[m] = h

es_table = pd.DataFrame(es_results, columns=["monitor", "epochs run", "train acc",
                                             "val acc", "val loss", "val CER"])
es_table.to_csv("logs/cnn_early_stopping.csv", index=False)
print(es_table)

best_monitor = es_table["monitor"][es_table["val acc"].idxmax()]
cnn_best = es_models[best_monitor]
cnn_history = es_histories[best_monitor]
cnn_best.save("checkpoints/cnn_best.keras")
print("selected monitor:", best_monitor, "-> saved checkpoints/cnn_best.keras")

# %%
# test set (only the selected model)
cnn_test_loss, cnn_test_acc = cnn_best.evaluate(X_test, Y_test, verbose=0)
cnn_test_cer = get_cer(cnn_best, X_test, Y_test)
print("CNN test loss:", cnn_test_loss)
print("CNN test acc:", cnn_test_acc)
print("CNN test CER:", cnn_test_cer)
print("MLP from milestone 2 (shallow): test acc 0.507, test CER 0.915")


# %%
def plot(history, name):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title(name + " loss")
    plt.xlabel("epoch")
    plt.legend(["train", "val"])

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])
    plt.title(name + " accuracy")
    plt.xlabel("epoch")
    plt.legend(["train", "val"])

    plt.savefig(name.replace(" ", "_") + ".png")
    plt.show()


plot(cnn_history, "CNN early stopping " + best_monitor)

# some examples from the test set
pred = cnn_best.predict(X_test[:5], verbose=0).argmax(axis=2)
true = Y_test[:5].argmax(axis=2)
for i in range(5):
    print("true:", ids_to_text(true[i]))
    print("cnn: ", ids_to_text(pred[i]))
    print()


# %% [markdown]
# # Part 2: Transfer learning
#
# We use VGG19, ResNet50 and MobileNetV2 with ImageNet weights. These models need 3 channels
# and their own preprocessing, so inside the model we invert the image back (dark text on light
# paper like normal photos), multiply by 255, copy the gray channel 3 times and call the
# preprocess_input of each model. The input stays 32 x 128 so we keep the same data.
# After the backbone the feature map is 1 x 4. We use Flatten (not global pooling) so the
# model still knows the left/right position, which is important for the character order.
#
# We train with early stopping on validation accuracy (patience 5) and keep the best weights.

# %%
WEIGHTS = "imagenet"
TL_EPOCHS = 30

backbones = {
    "VGG19": [keras.applications.VGG19, keras.applications.vgg19.preprocess_input],
    "ResNet50": [keras.applications.ResNet50, keras.applications.resnet50.preprocess_input],
    "MobileNetV2": [keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input],
}


def build_transfer(name, mode):
    # mode = "head"   -> only the new classification layer is trained
    # mode = "last3"  -> backbone frozen except its last 3 layers (+ the head)
    # mode = "extra"  -> backbone frozen, new conv + dense + dropout layers are added and trained
    net, preprocess = backbones[name]
    base = net(include_top=False, weights=WEIGHTS, input_shape=(IMG_H, IMG_W, 3))

    base.trainable = False
    if mode == "last3":
        base.trainable = True
        layers_with_weights = [l for l in base.layers if len(l.weights) > 0]
        for l in base.layers:
            l.trainable = False
        for l in layers_with_weights[-3:]:
            l.trainable = True

    inputs = keras.Input(shape=(IMG_H, IMG_W, 1))
    x = make_augmentation()(inputs)
    x = layers.Lambda(lambda t: (1 - t) * 255.0)(x)
    x = layers.Concatenate()([x, x, x])
    x = layers.Lambda(preprocess)(x)
    x = base(x, training=False)       # batch norm stays in inference mode

    if mode == "extra":
        x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Flatten()(x)
        x = layers.Dense(512, activation="relu", name="features")(x)
        x = layers.Dropout(0.3)(x)
    else:
        x = layers.Flatten(name="features")(x)

    x = layers.Dense(MAX_LEN * num_classes)(x)
    x = layers.Reshape((MAX_LEN, num_classes))(x)
    outputs = layers.Softmax()(x)
    return keras.Model(inputs, outputs, name=name + "_" + mode)


def train_transfer(name, mode, lr):
    keras.utils.set_random_seed(42)
    model = build_transfer(name, mode)
    compile_model(model, lr)
    early = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
    logger = keras.callbacks.CSVLogger("logs/" + name + "_" + mode + ".csv")
    h = model.fit(X_train, Y_train, validation_data=(X_val, Y_val), epochs=TL_EPOCHS,
                  batch_size=BATCH, callbacks=[early, logger], verbose=0)

    trainable = sum(np.prod(w.shape) for w in model.trainable_weights)
    val_loss, val_acc = model.evaluate(X_val, Y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)
    test_cer = get_cer(model, X_test, Y_test)
    print(name, mode, "lr =", lr, "-> val acc:", round(val_acc, 4), "test acc:", round(test_acc, 4))
    return model, [name, mode, lr, int(trainable), val_acc, test_acc, test_cer]


tl_results = []
best_tl_val = 0
best_tl_name = ""
best_tl_model = None


def keep_best(model, row):
    # remember the best model by validation accuracy (not test)
    global best_tl_val, best_tl_name, best_tl_model
    tl_results.append(row)
    if row[4] > best_tl_val:
        best_tl_val = row[4]
        best_tl_name = row[0] + "_" + row[1]
        best_tl_model = model


# %% [markdown]
# ## 2.1 Train only the classification layer
# The whole backbone is frozen, only the new output layer is trained (lr = 0.001).

# %%
for name in backbones:
    model, row = train_transfer(name, "head", 0.001)
    keep_best(model, row)

# %% [markdown]
# ## 2.2 Train only the last 3 layers
# The backbone is frozen except its last 3 layers that have weights. These layers are already
# trained on ImageNet, so we use a smaller learning rate (0.0001). A big learning rate would
# destroy the pretrained weights.

# %%
for name in backbones:
    model, row = train_transfer(name, "last3", 0.0001)
    keep_best(model, row)

# %% [markdown]
# ## 2.3 Add more layers
# The backbone is frozen. We add a conv layer, dropout, a dense layer with 512 neurons and
# dropout before the output. Only the new layers are trained (lr = 0.001).

# %%
for name in backbones:
    model, row = train_transfer(name, "extra", 0.001)
    keep_best(model, row)

tl_table = pd.DataFrame(tl_results, columns=["model", "mode", "learning rate", "trainable params",
                                             "val acc", "test acc", "test CER"])
tl_table.to_csv("logs/transfer_learning.csv", index=False)
print(tl_table)

# %% [markdown]
# ## 2.4 Save the best model
# The best one is chosen by validation accuracy.

# %%
best_tl_model.save("checkpoints/best_transfer.keras")
best_tl_model.save_weights("checkpoints/best_transfer.weights.h5")
print("best transfer model:", best_tl_name, "val acc:", best_tl_val)

# to load it again we build the same model and load the weights
# (load_model can not read the preprocess_input Lambda layer back)
best_name = best_tl_name.split("_")[0]
best_mode = best_tl_name.split("_")[1]
best_tl_model = build_transfer(best_name, best_mode)
best_tl_model.load_weights("checkpoints/best_transfer.weights.h5")


# %% [markdown]
# ## 2.5 Feature extractor + machine learning models
#
# We cut the saved model at the "features" layer (the layer before the output) and use it to
# get a feature vector for every image. There is no augmentation here because predict does not
# use it. We reduce the features with PCA (256) fitted on train only.
#
# The task has 20 outputs (one character per position), so we train one classifier for each
# position. We try SVM and Random Forest, choose by validation accuracy and then test.

# %%
extractor = keras.Model(best_tl_model.input, best_tl_model.get_layer("features").output)

F_train = extractor.predict(X_train, verbose=0)
F_val = extractor.predict(X_val, verbose=0)
F_test = extractor.predict(X_test, verbose=0)
print("features:", F_train.shape)

pca = PCA(n_components=min(256, F_train.shape[1], len(F_train)))
F_train = pca.fit_transform(F_train)
F_val = pca.transform(F_val)
F_test = pca.transform(F_test)

y_train = Y_train.argmax(axis=2)
y_val = Y_val.argmax(axis=2)
y_test = Y_test.argmax(axis=2)


def train_per_position(make_model):
    models = []
    for p in range(MAX_LEN):
        if len(set(y_train[:, p])) == 1:
            # only one class in this position, no need for a model
            models.append(y_train[0, p])
        else:
            m = make_model()
            m.fit(F_train, y_train[:, p])
            models.append(m)
    return models


def predict_per_position(models, F):
    pred = np.zeros((len(F), MAX_LEN), dtype=int)
    for p in range(MAX_LEN):
        if isinstance(models[p], (int, np.integer)):
            pred[:, p] = models[p]
        else:
            pred[:, p] = models[p].predict(F)
    return pred


ml_models = {
    "SVM": lambda: SVC(kernel="rbf", C=10),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}

ml_results = []
trained = {}
for name in ml_models:
    models = train_per_position(ml_models[name])
    trained[name] = models
    val_pred = predict_per_position(models, F_val)
    val_acc = (val_pred == y_val).mean()
    print(name, "-> val acc:", round(val_acc, 4))
    ml_results.append([name, val_acc])

best_ml = max(ml_results, key=lambda r: r[1])[0]
print("best ML model:", best_ml)

test_pred = predict_per_position(trained[best_ml], F_test)
ml_test_acc = (test_pred == y_test).mean()
ml_test_cer = cer_from_ids(test_pred, y_test)
print(best_ml, "test acc:", ml_test_acc, "test CER:", ml_test_cer)

# %%
# final comparison on the test set
final = pd.DataFrame({
    "model": ["MLP (milestone 2)", "CNN from scratch", best_tl_name, best_tl_name + " features + " + best_ml],
    "test acc": [0.507, cnn_test_acc, tl_table["test acc"][tl_table["val acc"].idxmax()], ml_test_acc],
    "test CER": [0.915, cnn_test_cer, tl_table["test CER"][tl_table["val acc"].idxmax()], ml_test_cer],
})
final.to_csv("logs/final_comparison.csv", index=False)
print(final)
