import pandas as pd
import os
import cv2

if 0:
    df = pd.read_csv("/cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDmAuthorGt.csv")

    print("\n\t Sample Data:\n", df.shape)

    imageFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/oneDmSynthetic/"

    for indx, imageName in enumerate(os.listdir(imageFolder)):
        
        img = cv2.imread(imageFolder+imageName)
        
        img.shape

    print("1")
    
if 1:
    df = pd.read_csv("/cluster/datastore/aniketag/writerClassification/writer-identification/data/styDiff_oneDmGtAll.csv")

    print("\n\t Sample Data:\n", df.shape)

    imageFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/"

    for indx, imageName in enumerate(os.listdir(imageFolder)):
        
        img = cv2.imread(imageFolder+imageName)
        
        img.shape

    print("1")