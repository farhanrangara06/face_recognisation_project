import cv2
import numpy as np
import os

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


DATASET_PATH = "dataset/faces/"

IMG_SIZE = (112,92)


def load_dataset(path):

    images=[]
    labels=[]

    label=0


    for person in sorted(os.listdir(path)):

        folder=os.path.join(path,person)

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


            images.append(
                img.flatten()
            )

            labels.append(label)


        label+=1


    return np.array(images).T,np.array(labels)




def run_pca(face_db,k):


    M=np.mean(
        face_db,
        axis=1,
        keepdims=True
    )


    Phi=face_db-M


    C=(Phi.T@Phi)/Phi.shape[1]


    values,V=np.linalg.eigh(C)


    idx=np.argsort(values)[::-1]


    V=V[:,idx]


    eigen=Phi@V


    eigen/=np.linalg.norm(
        eigen,
        axis=0,
        keepdims=True
    )


    Psi=eigen[:,:k].T


    return Psi,M




face_db,labels=load_dataset(
    DATASET_PATH
)



k_values=[10,20,30,50,75,100]


results=[]



for k in k_values:


    print("\nTesting k =",k)



    Psi,M=run_pca(
        face_db,
        k
    )


    Omega=Psi@(face_db-M)



    X=Omega.T


    X_train,X_test,y_train,y_test=train_test_split(

        X,
        labels,

        test_size=0.4,

        random_state=42,

        stratify=labels
    )



    scaler=StandardScaler()


    X_train=scaler.fit_transform(
        X_train
    )


    X_test=scaler.transform(
        X_test
    )



    ann=MLPClassifier(

        hidden_layer_sizes=(256,128),

        max_iter=500

    )


    ann.fit(
        X_train,
        y_train
    )


    acc=accuracy_score(

        y_test,

        ann.predict(X_test)

    )



    print(
        "Accuracy:",
        acc*100
    )


    results.append(
        acc*100
    )




print("\nRESULT")

for k,a in zip(k_values,results):

    print(
        "k =",k,
        " Accuracy =",round(a,2)
    )



import matplotlib.pyplot as plt


plt.plot(
    k_values,
    results,
    marker="o"
)


plt.xlabel(
    "Number of Eigenfaces (k)"
)


plt.ylabel(
    "Accuracy %"
)


plt.title(
    "PCA + ANN Accuracy vs k"
)


plt.grid()


plt.savefig(
    "accuracy_vs_k.png"
)


plt.show()