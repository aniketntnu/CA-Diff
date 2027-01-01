
import os
import pandas as pd

#labelfolderTrain =  "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/Mse_text_Phos_condi_FromScratchFullSamplingOOV1/"

#labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/styCrossAttention/"
#filePath = "./data/styCrossAttention.csv"

#labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res_1/"
#filePath = "./data/ckpt_Word_10head_7res_1.csv"

"""
labelfolderTrain ="/cluster/datastore/aniketag/allData/syntheticData/train//icdar2025/IAM/styleDiff/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt/"
filePath = "./data/styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt_1.csv"
"""

labelfolderTrain ="/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/diffusionPen/generatedData/"
filePath = "./data/diffPen2.csv"


print("\n\t is dir:",os.path.isdir(filePath))
allImages = os.listdir(labelfolderTrain)
print("\n\t allImages =",len(allImages))

#filePath = "./data/Mse_text_Phos_condi_FromScratchFullSamplingOOV1.csv"

with open(filePath,"w") as f:
    
    for indx,fileName in enumerate(os.listdir(labelfolderTrain)):

        writerID = fileName.split("_")[1]
        writerID = writerID.split("_")[0]
        
        #print("\n\t fileName:",fileName," ",writerID)
        #writerID = fileName.split("_")[0]
        
        text = fileName.split("_")[-1]
        text = text.split(".")[0]
        
        imgName = fileName.split(".png")[0]
        
        #f.write(writerID+","+imgName+","+text+"\n")        
        f.write(writerID+" "+imgName+"\n")        
            
    
    
    




