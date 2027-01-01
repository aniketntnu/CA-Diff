import os
import sys
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

lang = ["NOR","ENG"][1]

print("\n\t language:",lang)

allInOneIndx = 0
MAX_CHARS = [18,42][allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25

print("\n\t MAX_CHARS=",MAX_CHARS)

if lang == "ENG":
    gt_train = ["/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/gnhk_1.txt"][0]    

    #gt_train = ["./gt/charWordTrainIamAnnotation.txt","./gt/characterWordLevelAnnotation.txt","./gt/IAM64_train.txt","./gt/gan.iam.tr_va.gt.filter27",'./gt/results_IAM_train.filter27',"./gt/gan.iam.tr_va.gt.filter27"][-1]
elif lang == "NOR":
    gt_train = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian_gt/norwegian9000_train_0_All.filter27"

if lang == "ENG":
    dataIndx = 1
elif lang == "NOR":
    dataIndx = 0

iam_path = [
            "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian/",
            "/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/gnhk_1.txt",
            '/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/'
            ][dataIndx]

print("\n\t 1.gnhk_path=",iam_path)

csvRead = [None,"/cluster/datastore/aniketag/newHTR/HTR-best-practices/allResults/IAM/resultsTrainForDiffusion.csv",None][allInOneIndx]

baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/GNHK/" # original models
baseModelDir = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/GNHK/rebutal/" # rebutal models

authorBasePath = [
                  baseModelDir+"/models/CVL/4head_1res_CvlOfficialSplit_textPhos_icpr/",
                  baseModelDir,
                  ][1]
# charWord
ckptModelName =[
                "4head_res_GNHK_styleDiff.pt"][0]

emaModelName  = [
                "4head_res_GNHK_ema_styleDiff.pt"
                ][0]

    
if lang == "ENG":
    saveModelName = [authorBasePath,authorBasePath][0]
