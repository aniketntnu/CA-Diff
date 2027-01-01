import os
import sys
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

lang = ["NOR","ENG"][1]

print("\n\t 1.language:",lang)

allInOneIndx = 0
MAX_CHARS = [20,42][allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25

print("\n\t MAX_CHARS=",MAX_CHARS)

if lang == "ENG":
    gt_train = ["./gt/diffPen.txt","./gt/IAM64_train.txt","./gt/gan.iam.tr_va.gt.filter27",'./gt/results_IAM_train.filter27',"./gt/gan.iam.tr_va.gt.filter27"][0]
elif lang == "NOR":
    gt_train = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian_gt/norwegian9000_train_0_All.filter27"

if lang == "ENG":
    dataIndx = 1
elif lang == "NOR":
    dataIndx = 0

iam_path = [
            "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian/",
            '/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/'
            ][dataIndx]

print("\n\t 1.iam_path=",iam_path)

csvRead = [None,"/cluster/datastore/aniketag/newHTR/HTR-best-practices/allResults/IAM/resultsTrainForDiffusion.csv",None][allInOneIndx]

authorBasePath = ["/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/IAM/styCrossAttentionTrain10HeadOneDmGt/"][allInOneIndx]
# charWord
ckptModelName =["ckpt_DiffPen.pt"][allInOneIndx]

emaModelName  = ["ema_ckpt_DiffPen.pt"][allInOneIndx]

if lang == "ENG":
    save_path = [authorBasePath+"/models/"+ckptModelName][-1]

elif lang == "NOR":
    save_path = []

if lang == "ENG":
    saveModelName = ckptModelName
elif lang == "NOR":
    saveModelName = "temp.pt"
    