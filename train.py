import cv2
import numpy as np
import os
import pickle

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

DATASET_PATH = "dataset/faces/"
IMG_SIZE = (112,92)
K = 10


def load_dataset(path):
    images = []
    labels = []
    label = 0

    for person in sorted(os.listdir(path)):
        folder = os.path.join(path, person)

        if not os.path.isdir(folder):
            continue

        print("Loading:", person)

        for file in sorted(os.listdir(folder)):
            if not file.lower().endswith((".png",".jpg",".jpeg",".bmp",".pgm")):
                continue

            img = cv2.imread(os.path.join(folder,file), cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))

            images.append(img.flatten())
            labels.append(label)

        label += 1

    if len(images) == 0:
        raise Exception("No images found in dataset/faces/")

    return np.array(images).T, np.array(labels)


def apply_pca(face_db):
    M = np.mean(face_db, axis=1, keepdims=True)
    Phi = face_db - M

    C = (Phi.T @ Phi) / Phi.shape[1]

    values, V = np.linalg.eigh(C)

    idx = np.argsort(values)[::-1]
    V = V[:, idx]

    eigenvectors = Phi @ V
    eigenvectors /= np.linalg.norm(eigenvectors, axis=0, keepdims=True)

    Psi = eigenvectors[:, :K].T
    Omega = Psi @ Phi

    return M, Psi, Omega


def train_ann(Omega, labels):
    X = Omega.T
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(256,128),
        max_iter=500,
        random_state=42
    )

    print("Training ANN...")
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print("Accuracy:", acc*100, "%")

    return model, scaler


face_db, labels = load_dataset(DATASET_PATH)

M, Psi, Omega = apply_pca(face_db)

ann, scaler = train_ann(Omega, labels)

pickle.dump(ann, open("ann.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))
pickle.dump(M, open("mean.pkl","wb"))
pickle.dump(Psi, open("eigen.pkl","wb"))

print("Training completed. Model saved.")
