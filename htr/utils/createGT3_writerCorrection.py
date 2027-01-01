"""
    this code creates a ground truth file fraom a folder containing images
"""

import pandas as pd
import os
import pandas as pd

if 0:
    df = pd.read_csv("/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/utils/words.csv")

    print("\n\t df.head() = ",df.head())

#folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/z_wordStylist/set"+str(setIndx)+"/"
#folderPath ="/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/"

folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/"
fileDumpPath = folderPath + "/GT/"

os.makedirs(fileDumpPath,exist_ok=True)

#folder = ["charIndex_0","charIndex_1","charIndex_2","charIndex_3",]
#folder = ["styCrossAttentionTrain10HeadOneDmGt"]
# folderPath ="/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadOneDmGt/"

folder = ["oneDmSynthetic"]
charIndex = 0

folderPath = folderPath + folder[charIndex] + "/"

allImages = os.listdir(folderPath)
print("\n\t allImages =",allImages[:10])

with open(fileDumpPath+"oneDmGtAuthorSyntheticAll.txt","w") as f:

    for indx, imageName in enumerate(allImages):
        
        """
        if indx == 10:
            print("\n\t indx:",indx)

            break
        """
        if not imageName.endswith(".png"):
            continue
        
        else:
            print("\n\t imageName:",imageName)  
            text = imageName.split("_")[-1]
            text = text.split(".png")[0]
            #text = text.replace("_0","")
            
            if text==",":
                continue
        
            writerID = imageName.split("_")[1]
            
            print("\n\t writerID:",writerID)
            writerID = writerID.split("_")[0]
            
            imageName = imageName.split(".png")[0]
            
            basename = imageName.split("_")[0]
            
            """
            print("\n\t writerID:",writerID)
            print("\n\t imageName:",imageName)
            print("\n\t text:",text)
            """
            f.write(writerID+","+imageName+" "+text+"\n")            


print("\n\t GT file created:",fileDumpPath+"oneDmGtAuthorSyntheticAll.txt")
#print("GT file created for charIndex:",charIndex,"set:",setIndx)