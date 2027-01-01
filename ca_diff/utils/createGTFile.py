"""
    this code creates a ground truth file fraom a folder containing images
"""

import pandas as pd
import os


#basePath = "/cluster/datastore/aniketag/allData/syntheticData/train/CVL/"

#folderPath = "/cluster/datastore/aniketag/allData/CVL/allCrops_preprocess//"

folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/icprRebuitalWordStylist/"

allImages = os.listdir(folderPath)
print("\n\t allImages =",allImages[:10])

with open("/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/wordStylistAuthorModelEarlySampling.txt","w") as f:

    for indx, imageName in enumerate(allImages):
        
        if not imageName.endswith(".png"):
            continue
        
        else:
            
            text = imageName.split("_")[-1]
            text = text.split(".png")[0]
            
            writerID = imageName.split("_")[1]
            writerID = writerID.split("_")[0]
            
            imageName = imageName.split(".png")[0]
            
            """
            print("\n\t writerID:",writerID)
            print("\n\t imageName:",imageName)
            print("\n\t text:",text)
            """
            f.write(writerID+","+imageName+" "+text+"\n")            
        