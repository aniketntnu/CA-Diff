"""
    1.check iamPath,
    2. gt_train file
    3. language,MAX_CHARS,
    4.loadPrev,baseModelDir,authorBasePath,ckptModelName,emaModelName,save_path
    5. variation encoder saved images
    6.no of writers
    7.global embedding path
"""

import os
import sys
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

lang = ["NOR","ENG","GerEng"][0]

print("\n\t language:",lang)

allInOneIndx = 1

if lang == "NOR":
    MAX_CHARS = 25
elif lang == "GerEng":
    MAX_CHARS = 13

print("\n\t MAX_CHARS=",MAX_CHARS)
# /global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist trainSplitIamDAachen.txt
    
if lang == "NOR":
    gt_train = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian9000_train_0_All.filter27"
    #"/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_train_data.txt"

if lang == "NOR":
    dataIndx = 0
    
csvRead = ["/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/IAM/lineData.csv",None][0]

#baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/"

#baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/CVL/"

authorBasePath = ["",
                  "/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_4Res_Style//"][allInOneIndx]

ckptModelName =["","ckpt_1.pt"][allInOneIndx]

emaModelName  = ["","ema_1.pt" ][allInOneIndx]

#globalStylePath = "/cluster/datastore/aniketag/allData/norwegian/cropWriterStyleEmbMobilenetV2Norwegian.pkl"

globalStylePath = "/cluster/datastore/aniketag/allData/norwegian/cropWrterClassStyEmbMobilenetV2Nor.pkl"

if lang == "NOR":
    save_path = [authorBasePath][0]

if lang == "NOR":
    saveModelName = ckptModelName
    
#optModelName = ["optim_Mse_text_Phos_condi_FromScratch.pt"][0]
device = "cuda:1"

