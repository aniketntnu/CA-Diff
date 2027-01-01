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

lang = ["NOR","ENG","GerEng"][1]

print("\n\t language:",lang)

allInOneIndx = 3
MAX_CHARS = [10,10,"",18][allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25
elif lang == "GerEng":
    MAX_CHARS = 18

print("\n\t MAX_CHARS=",MAX_CHARS)
# /global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist trainSplitIamDAachen.txt
if lang == "ENG":
    gt_train = ["/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/gnhk_1.txt"][0]    


if lang == "ENG":
    dataIndx = 1
    

#baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/"

baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/GNHK/" # original models
baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/GNHK/rebutal/" # rebutal models

authorBasePath = [
                  baseModelDir+"/models/CVL/4head_1res_CvlOfficialSplit_textPhos_icpr/",
                  baseModelDir,
                  ][1]

ckptModelName =[
                "4head_res_GNHK_styleDiff.pt"][0]

emaModelName  = [
                "4head_res_GNHK_ema_styleDiff.pt"
                ][0]

if lang == "ENG":
    save_path = [authorBasePath][0]
elif lang == "NOR":
    save_path = ["/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/wordStylist/models/Norwegian/Mse_Nor_text_condi_FromScratch/models/",
                 "/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/wordStylist/models/Norwegian/Mse_Nor_text_Phos_condi_FromScratch/"][allInOneIndx]
elif lang == "GerEng":
    save_path = ["","",authorBasePath][2]

if lang == "ENG":
    saveModelName = [authorBasePath,authorBasePath][0]
elif lang == "NOR":
    saveModelName = "temp.pt"
elif lang == "GerEng":
    saveModelName = [ckptModelName,authorBasePath][0]
    
#optModelName = ["optim_Mse_text_Phos_condi_FromScratch.pt"][0]
device = "cuda"

