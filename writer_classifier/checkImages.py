
import os
import pandas as pd

#labelfolderTrain =  "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/Mse_text_Phos_condi_FromScratchSameWriter/" 

#labelfolderTrain =  "/cluster/datastore/aniketag/allData/syntheticData/train/Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter/"

#"/cluster/datastore/aniketag/allData//syntheticData/train/IAMD/IamDAachen_2_len_50_head_10_res_7//"
#df = pd.read_csv("/cluster/datastore/aniketag/writerClassification/writer-identification/data/largeWriterOnlyTrainSplittedWriterClassification.csv")

#filePath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/gan_iam_syntheticWordStylist_va_gt22.csv"

#labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/styCrossAttention/"
#filePath = "./data/styCrossAttention.csv"

labelfolderTrain = "/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res_1/"
filePath = "./data/wordStylist.csv"


#filePath = labelfolderTrain #"/cluster/datastore/aniketag/writerClassification/writer-identification/data/gan_iam_syntheticTest_va_gt2.csv"

df = pd.read_csv(filePath)

missCount =0
hitCount = 0
allImages = os.listdir(labelfolderTrain)
exp = 0

for indx,row in df.iterrows():
    
    try:
        #imgName = row["Word_ID"]+".png" 

        imgName = row["line_id"]+".png" 


        #imgName = row["line_id"]+".png"
        
        if imgName not in allImages:
            missCount+=1
            print("\n\t not present:",imgName," missCount:",missCount," hitCount:",hitCount)
            
        elif imgName in allImages:
            hitCount+=1
    except Exception as e:
        exp+=1
                
    
    
print("\n\t not present:"," missCount:",missCount,"\t hitCount:",hitCount," exp:",exp)
    
    
    
    
    
    
    



