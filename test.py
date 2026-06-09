import cv2
import pickle
import numpy as np


IMG_SIZE=(112,92)


# Load trained model

ann = pickle.load(
    open("ann.pkl","rb")
)


scaler = pickle.load(
    open("scaler.pkl","rb")
)


M = pickle.load(
    open("mean.pkl","rb")
)


Psi = pickle.load(
    open("eigen.pkl","rb")
)



# Test image

IMAGE_PATH = "dataset/faces/Ileana/face_7.jpg"



img = cv2.imread(
    IMAGE_PATH,
    cv2.IMREAD_GRAYSCALE
)



if img is None:

    print("Image not found")

    exit()



img = cv2.resize(
    img,
    (IMG_SIZE[1],IMG_SIZE[0])
)



# Convert image to vector

face = img.flatten().reshape(
    -1,1
)



# Mean zero

face = face - M



# PCA projection

omega = Psi @ face



omega = omega.T



# Standardize

omega = scaler.transform(
    omega
)



# Predict

result = ann.predict(
    omega
)



print(
    "Recognized person label:",
    result[0]
)