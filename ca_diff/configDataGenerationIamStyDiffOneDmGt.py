import os
import sys
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

lang = ["NOR","ENG"][1]

print("\n\t language:",lang)

allInOneIndx = 0
MAX_CHARS = [25,42][allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25

print("\n\t MAX_CHARS=",MAX_CHARS)

if lang == "ENG":
    gt_train = ["./gt/charWordTrainIamAnnotation.txt","./gt/characterWordLevelAnnotation.txt","./gt/IAM64_train.txt","./gt/gan.iam.tr_va.gt.filter27",'./gt/results_IAM_train.filter27',"./gt/gan.iam.tr_va.gt.filter27"][-1]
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

authorBasePath = ["/cluster/datastore/aniketag/allData/diffPen/models/icdar2025/rebutal/IAM/models/","/cluster/datastore/aniketag/allData/wordStylist/models/CVL/icdar_2025/"][allInOneIndx]
# charWord
ckptModelName =["ckpt_OneDMGt.pt","ckpt_OneDMGtReal.pt","ckpt_diffPenGtOnlyMidStyle.pt","ocrCkpt.pt"][allInOneIndx]

emaModelName  = ["ema_ckpt_OneDMGt.pt","ema_ckpt_OneDMGtReal.pt","ema_ckpt_diffPenGtOnlyMidStyle.pt","EmaOcrCkpt.pt"][allInOneIndx]

if lang == "ENG":
    save_path = ["/cluster/datastore/aniketag/allData/wordStylist/models/IAM/ocrLoss/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/multiHeadsameStyleCrop/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/multiHead/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/MulHdsSameImgCdtWithWrIDEmbAdd/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/styCrossAttention/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/contextStyler/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/wordEmb/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charMaps/"][-1]

elif lang == "NOR":
    save_path = []

if lang == "ENG":
    saveModelName = ["ckpt.pt"][allInOneIndx]
elif lang == "NOR":
    saveModelName = "temp.pt"
    
#optModelName = ["optim_Mse_text_Phos_condi_FromScratch.pt"][0]
