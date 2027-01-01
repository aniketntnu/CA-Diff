
import sys
import os

device = "cuda:1"
device1 = 1

#batchSize = 64

###################################################################

#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

lang = ["NOR","ENG"][1]
print("\n\t language:",lang)

allInOneIndx = 0
MAX_CHARS = [10,42][allInOneIndx]

if lang == "NOR":
    MAX_CHARS = 25

print("\n\t MAX_CHARS=",MAX_CHARS)

"""
    annotation files path
"""
# /cluster/datastore/aniketag/newWordStylist/WordStylist/gt/OovAllWriterGenData.txt
if lang == "ENG":
    gtPath = ["./gt/gan.iam.tr_va.gt.filter27","./gt/genChar2.txt","./gt/charWordTrainIamAnnotation.txt","./gt/alWritersAlpha.txt","./gt/OovAllWriterGenData.txt","./gt/outOfVocIAM.txt",'./gt/results_IAM_train.filter27',
                "./gt/gan.iam.test.gt.filter27"][allInOneIndx]
elif lang == "NOR":
    gtPath = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian_gt/norwegian9000_train_0_All.filter27"

##gtIndx  = 1 
##gtPath = ["./gt/gan.iam.tr_va.gt.filter27","./gt/gan.iam.tr_va.gt.filter27","./gt/gan.iam.test.gt.filter27"][gtIndx]
print("\n\t gt_train:",gtPath)


if lang == "ENG":
    dataIndx = 1
elif lang == "NOR":
    dataIndx = 0

iam_path = [
            "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess_norwegian/",
            '/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/'
            ][dataIndx]




################################################################
allInOneIndx = 0
#MAX_CHARS = [10,42][allInOneIndx]



##################################################################


"""
    choose 
"""
"""
    data generation path
"""

#dumpBasePath = "/cluster/datastore/aniketag/HTR-best-practices/data/syntheticData//"

dumpBasePath = "/cluster/datastore/aniketag/allData//syntheticData//"

# python3 regenerateFromtrain2.py > ./allTxt/Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter
indx = 0
split = ["train","test","outOfVocab"][indx]+"//"
print("\n\t generating data split:",split)

batchIndx = -1


###########################################################


"""
    saving paths
"""

savePathIndx = 0
savePath = ["./dataGenPipeline/","./authorPlusHtrBestCTCMseFromScratch/","./authorPlusHtrBestFineTuneOnlyCTCnoMSE/",
            "./authorPlusHtrBestFineTune/","./htrPreprocessAgain/"][savePathIndx]

if lang == "ENG":
    savePath = ["./dataGenPipeline/","./authorPlusHtrBestCTCMseFromScratch/","./authorPlusHtrBestFineTuneOnlyCTCnoMSE/",
            "./authorPlusHtrBestFineTune/","./htrPreprocessAgain/"][savePathIndx]
    
    batchFolder = ["batch1","batch2","batch3","batch4","batch5","batch6","batch7","batch8",
                "Mse_text_Phos_condi_FromScratch_batch1",
                "Mse_text_Phos_condi_FromScratch_FullSampling",
                "Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter",
                "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter1",
                "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter2",
                "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter3",
                "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter4",
                "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter5",
                "Mse_Style_text_condi_FromScratch"
                ][batchIndx]+"//"
    
elif lang == "NOR":
    batchFolder = ["norwegian9000"][batchIndx]+"//"


savePath = dumpBasePath+split+batchFolder
savePath1 = dumpBasePath+split

print("\n\t savePath:",savePath," \t savePath1:",savePath1)

os.makedirs(savePath1,exist_ok=True)
os.makedirs(savePath,exist_ok=True)

###########################################################



dst_dir = '/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/' 
stableDiffPath = "/cluster/datastore/aniketag/WordStylist/stableDiffusion/"



"""
    diffusion model path
    working configuration
    
    "/cluster/datastore/aniketag/WordStylist/trainedModels/authorPlusHtrBestFineTuneOnlyCTCnoMSE/models/",
    "ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt"
    "ema_ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt"
"""

modelIndx = 2

if lang == "ENG":

    authorBasePath = [
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/Mse_text_Phos_condi_FromScratch/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charImage/models/models/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/authorsModel/models/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charImage/models/models/models/"][modelIndx]
elif lang == "NOR":
    authorBasePath = ["/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_Phos_condi_FromScratch//"][0]
    
#modelIndx,modelIndx1 = 3,3

modelIndx,modelIndx1 = 2,2

#loadPrevPath
if lang == "ENG":
    ckptModelName =["ckpt_Mse_text_Phos_condi_FromScratch.pt","ckpt_charLevelEmb.pt","ckpt.pt","ema_charLevelEmb.pt"][modelIndx]
elif lang == "NOR":
    ckptModelName = "/models/ckpt_temp.pt"

if lang == "ENG":
    emaModelName  = ["ema_Mse_text_Phos_condi_FromScratch.pt","ckpt_charLevelEmb.pt","ckpt.pt","ema_charLevelEmb.pt"][modelIndx1]
elif lang == "NOR":
    emaModelName  = "/models/ema_temp.pt"

######################################################################################################
topIndxPer = 0.2

#    modelPath = "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charImage/models/models/models/ema_charLevelEmb_1200.pt"

######################################################################################################