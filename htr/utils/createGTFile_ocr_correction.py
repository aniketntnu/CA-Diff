"""
    this code creates a ground truth file fraom a folder containing images
"""

import pandas as pd
import os
import pandas as pd

# a01-000u-00-00_0_A.png


df = pd.read_csv("/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/utils/words.csv")

print("\n\t df.head() = ",df.head())

setIndx = 1
folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/z_wordStylist/set"+str(setIndx)+"/"
fileDumpPath = folderPath + "/GT/"

os.makedirs(fileDumpPath,exist_ok=True)

folder = ["charIndex_0","charIndex_1","charIndex_2","charIndex_3",]

charIndex = 0

folderPath = folderPath + folder[charIndex] + "/"

allImages = os.listdir(folderPath)
print("\n\t allImages =",allImages[:10])

with open(fileDumpPath+"charIndex_"+str(charIndex)+"_"+str(setIndx)+".txt","w") as f:

    for indx, imageName in enumerate(allImages):
        
        """
        if indx == 10:
            print("\n\t indx:",indx)

            break
        """
        if not imageName.endswith(".png"):
            continue
        
        else:
            #print("\n\t imageName:",imageName)  
            text = imageName.split("__")[-1]
            text = text.split(".png")[0]
            text = text.replace("_0","")
            
            
            writerID = imageName.split("_")[1]
            writerID = writerID.split("_")[0]
            
            imageName = imageName.split(".png")[0]
            
            basename = imageName.split("_")[0]
            
            """
            print("\n\t writerID:",writerID)
            print("\n\t imageName:",imageName)
            print("\n\t text:",text)
            """
            f.write(writerID+","+imageName+" "+text+"\n")            

print("GT file created for charIndex:",charIndex,"set:",setIndx)