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

device = "cuda:1"
device1 = 0

lang = ["NOR","ENG","GerEng"][0]

print("\n\t language:",lang)

indx = 0
split = ["train","test","outOfVocab"][indx]+"//"
print("\n\t generating data split:",split)


allInOneIndx = 3
MAX_CHARS = [10,10,"",25][allInOneIndx]




if lang == "NOR":
    MAX_CHARS = 25
elif lang == "GerEng":
    MAX_CHARS = 13

print("\n\t MAX_CHARS=",MAX_CHARS)
# /global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist trainSplitIamDAachen.txt
    
if lang == "NOR":
    #gt_train = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_train_data.txt"
    gt_train = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_test_data.txt"

if lang == "NOR":
    dataIndx = 0
    
iam_path = [
            "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian/"][dataIndx]


authorBasePath = ["","","",
                  "/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_4Res_Style//"][allInOneIndx]

ckptModelName =["","","","ckpt.pt"][allInOneIndx]

emaModelName  = ["","","","ema.pt" ][allInOneIndx]

globalStylePath = "/cluster/datastore/aniketag/allData/norwegian/cropWriterStyleEmbMobilenetV2Norwegian.pkl"

if lang == "NOR":
    save_path = [authorBasePath,
                 "/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_4Res_Style//models/"][0]
 
if lang == "NOR":
    batchFolder = ["norwegian9000"][0]   

device = "cuda:1"
