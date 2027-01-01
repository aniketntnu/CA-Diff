import os
import pandas as pd

#path = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian/styCrossAttentionTrain10Head/"

path = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"

allImages = os.listdir(path)

for indx,imgName in enumerate(allImages):
    if imgName.endswith(".png"):
        #print(imgName)
        newName = imgName.split(".tif_")[0]
        #newName = imgName+".jpg"
        os.rename(path+imgName, path+newName+".png")
    else:
        print("Not a png file")
        continue