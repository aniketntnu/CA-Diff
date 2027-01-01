import os
import pandas as pd

labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/generatedData/"

allFiles = os.listdir(labelfolderTrain)

print("\n\t len(allFiles)=",len(allFiles))

find,miss = 0,0

missFiles = []

for indx, imgName in enumerate(allFiles):
    
    if indx %100 ==0:
        print("\n\t indx:",indx)
    
    imgName2 = imgName.split("_")[0]+".png"
    os.rename(labelfolderTrain+imgName,labelfolderTrain+imgName2)

print(f"\n✅ Renamed {len(allFiles)} files in {labelfolderTrain}")
