import cv2
import pickle
import numpy as np
import os


IMG_SIZE=(112,92)



# Load trained files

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



# -----------------------------
# Calculate threshold
# -----------------------------

DATASET_PATH="dataset/faces/"


errors=[]



for person in os.listdir(DATASET_PATH):

    folder=os.path.join(
        DATASET_PATH,
        person
    )


    if not os.path.isdir(folder):
        continue



    for file in os.listdir(folder):

        if not file.lower().endswith(
            (".jpg",".png",".jpeg")
        ):
            continue



        img=cv2.imread(
            os.path.join(folder,file),
            0
        )


        img=cv2.resize(
            img,
            (92,112)
        )



        face=img.flatten().reshape(
            -1,1
        )



        face_zero=face-M



        omega=Psi@face_zero



        reconstructed=Psi.T@omega+M



        error=np.linalg.norm(
            face-reconstructed
        )


        errors.append(error)




threshold=np.percentile(
    errors,
    95
)



print(
    "Imposter threshold:",
    threshold
)




# -----------------------------
# Test Image
# -----------------------------


IMAGE_PATH=input(
    "Enter test image path: "
)



img=cv2.imread(
    IMAGE_PATH,
    0
)



if img is None:

    print("Image not found")

    exit()



img=cv2.resize(
    img,
    (92,112)
)



face=img.flatten().reshape(
    -1,1
)



face_zero=face-M



omega=Psi@face_zero



# reconstruction

rebuild=Psi.T@omega+M



error=np.linalg.norm(
    face-rebuild
)



print(
    "Reconstruction error:",
    error
)




if error > threshold:


    print(
        "UNKNOWN PERSON / IMPOSTER"
    )


else:


    omega=omega.T


    omega=scaler.transform(
        omega
    )


    result=ann.predict(
        omega
    )


    print(
        "Recognized person label:",
        result[0]
    )