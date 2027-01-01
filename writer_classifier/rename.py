import os
import pandas as pd

filePath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/gan_iam_tr_va_gt.csv"

df = pd.read_csv(filePath)

basePath = "/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res/"
allFiles = os.listdir(basePath)

#allFiles = [f.split("__")[0] for f in allFiles]

print("\n\t len(allFiles)=",len(allFiles))

find,miss = 0,0

missFiles = []
for indx, imgName in enumerate(allFiles):
    
    if indx %100 ==0:
        print("\n\t indx:",indx)
    
    imgName2 = imgName.split("_")[0]+".png"
    os.rename(basePath+imgName,basePath+imgName2)
    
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



