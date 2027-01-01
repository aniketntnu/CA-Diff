import os
import pandas as pd

#filePath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/gan_iam_tr_va_gt.csv"

filePath = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/gan_iam_tr_va_gt.csv"
filePath2 = "//cluster/datastore/aniketag/writerClassification/writer-identification/data//gan_iam_syntheticWordStylist_va_gt2.csv"

df = pd.read_csv(filePath)

#folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter/"
folderPath = "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/"
#allFiles = os.listdir("/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res/")

allFiles = os.listdir(folderPath)

#allFiles = [f.split("__")[0] for f in allFiles]

d = {}

for f in allFiles:
    
    val = f.split(".png")[0]
    key = f.split("__")[0]

    d[key] = val


allFiles = [f.split("__")[0] for f in allFiles]

print("\n\t len(allFiles)=",len(allFiles))

find,miss = 0,0

missFiles = []

#print("\n\t head:\n",df.head())




with open(filePath2,"w") as f:

    for indx, row in df.iterrows():
        # writer_id,line_id
        writerID = row["writer_id"]
        line_id = row["line_id"] 
        #line_id = line_id.split("__")[0]
        word = row["Text"]
        
        if line_id in allFiles:
            find+=1
            try:
                f.write(str(writerID)+","+d[line_id]+","+str(word)+"\n")
            except Exception as e:
                print("\n\t text:",row)
            
        else:
            
            #print("\n\t miss:",line_id)
            missFiles.append(line_id)
            miss+=1
        
        
print("\n\t find:",find," \t miss:",miss)
print("\n\t missFiles:",len(missFiles))
    
"""
    
         miss: e01-102-07

         miss: e04-011-02

         miss: e04-026-02

         miss: e04-109-00

         miss: e04-109-04

         miss: e04-030-01

         miss: e07-012-05

         miss: e04-015-03

         miss: e04-015-07

"""



