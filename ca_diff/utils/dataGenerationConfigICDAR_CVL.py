"""
    1.check iamPath,
    2. gt_train file
    3. language,MAX_CHARS,
    4.loadPrev,baseModelDir,authorBasePath,ckptModelName,emaModelName,save_path
    5. variation encoder saved images
    6.no of writers
    7.global embedding path
"""
# python3 inferenceCVL.py &>./logs/styCrossAttention/inferStyCrossAttTrain10HeadCVL.txt
import os
import sys
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

#dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"

dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/pahse2/cvlMidLayerDeactivate/"

print("\n\t global dumpPath:",dumpPath)
device = "cuda:1"
device1 = 0

lang = ["NOR","ENG","GerEng"][2]

print("\n\t language:",lang)

allInOneIndx = 3
MAX_CHARS = [10,10,"",13][0]#[allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25
elif lang == "GerEng":
    MAX_CHARS = 13

print("\n\t MAX_CHARS=",MAX_CHARS)
# /global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist trainSplitIamDAachen.txt
if lang == "ENG":
    gt_train = [
                "/global/D1/projects/ZeroShot_Word_Recognition/E2E/newWordStylist/lineStylist/WordStylist/gt/charLevelIamAnnotationTrain.txt",
                "./gt/gan.iam.tr_va.gt.filter27",
                '/global/D1/projects/ZeroShot_Word_Recognition/E2E/newWordStylist/lineStylist/WordStylist/gt/results_IAM_train.filter27',
                "/global/D1/projects/ZeroShot_Word_Recognition/E2E/movement/WordStylist/gt/gan.iam.tr_va.gt.filter27",][allInOneIndx]
    
    iam_path = '/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/IAM//'
    
    vaeFromDictPath = "/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist/writerStyle/imageWordLineVae3.pkl"
    vaeFromDictPath ="/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist/writerStyle/imageWordLineVae3OnlyChar.pkl"
    globalStylePath = "/cluster/datastore/aniketag/allData/wordStylist/cropWriterStyleEmbMobilenetV2.pkl"

elif lang == "NOR":
    gt_train = "/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/wordStylist/allCrops_preprocess_norwegian_gt/norwegian9000_train_0_All.filter27"
elif lang == "GerEng":
    gt_train ="/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/cvlTrain.txt"
    iam_path =""
    vaeFromDictPath = "/cluster/datastore/aniketag/allData/CVL/imageWordCVLVae.pkl"

    globalStylePath = "/cluster/datastore/aniketag/allData/CVL/cropWriterStyleEmbMobilenetV2CVL.pkl"

if lang == "ENG":
    dataIndx = 1
elif lang == "NOR":
    dataIndx = 0
elif lang == "GerEng":
    dataIndx = 3
    
csvRead = ["/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/IAM/lineData.csv",None][0]

baseModelDir = ["",
                "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/CVL/"][1]

authorBasePath = [
                  baseModelDir+"/models/",
                  ][0]
# /cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/CVL/models/ckpt.pt
ckptModelName =["4head_1res_CVL.pt",
                "4head_1res_CVL_textPhos.pt",
                "4head_1res_globalStyleFromResnet_CVL.pt"
                ,"ckpt.pt"][-1]

emaModelName  = ["4head_1res_CVL.pt",
                "4head_1res_CVL_textPhos.pt",
                "4head_1res_globalStyleFromResnet_CVL.pt",
                 "ema_ckpt.pt"][-1]

if lang == "ENG":
    save_path = [authorBasePath][0]
elif lang == "NOR":
    save_path = ["/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/wordStylist/models/Norwegian/Mse_Nor_text_condi_FromScratch/models/",
                 "/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/wordStylist/models/Norwegian/Mse_Nor_text_Phos_condi_FromScratch/"][allInOneIndx]
elif lang == "GerEng":
    save_path = ["","",authorBasePath][2]

if lang == "ENG":
    saveModelName = [authorBasePath,authorBasePath][0]#[allInOneIndx]
elif lang == "NOR":
    saveModelName = "temp.pt"
elif lang == "GerEng":
    saveModelName = ""
    
#optModelName = ["optim_Mse_text_Phos_condi_FromScratch.pt"][0]
device = "cuda"

