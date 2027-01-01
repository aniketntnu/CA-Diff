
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
    gtPath = ["./gt/genChar.txt","./gt/charWordTrainIamAnnotation.txt","./gt/alWritersAlpha.txt","./gt/OovAllWriterGenData.txt","./gt/outOfVocIAM.txt","./gt/gan.iam.tr_va.gt.filter27",'./gt/results_IAM_train.filter27',
                "./gt/gan.iam.test.gt.filter27"][-1]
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


"""
if lang == "ENG":
    save_path = ["./models/Mse_text_Phos_condi_FromScratch/","./models/Mse_Transcription_OcrPred_FromScratch/"][allInOneIndx]
elif lang == "NOR":
    save_path = ["/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_condi_FromScratch/models/",
                 "/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_Phos_condi_FromScratch/"][allInOneIndx]
"""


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

"""
batchFolder = ["batch1","batch2","batch3","batch4","batch5","batch6","batch7","batch8",
               "Mse_text_Phos_condi_FromScratch_batch1",
               "Mse_text_Phos_condi_FromScratch_FullSampling",
               "Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter",
               "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter1",
               "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter2",
               "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter3",
               "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter4",
               "Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter5"][batchIndx]+"//"
               

print("\n\t batchFolder:",batchFolder)
"""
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
                "Mse_Style_text_condi_FromScratch",
                "styCrossAttention","wordEmb","styCrossAttentionTrain10Head",
                ][batchIndx]+"//"
    
elif lang == "NOR":
    batchFolder = ["norwegian9000"][batchIndx]+"//"


savePath = dumpBasePath+split+batchFolder
savePath1 = dumpBasePath+split

print("\n\t savePath:",savePath," \t savePath1:",savePath1)

os.makedirs(savePath1,exist_ok=True)
os.makedirs(savePath,exist_ok=True)

###########################################################



dst_dir = '/cluster/datastore/aniketag/allData/wordStylist' 
stableDiffPath = "/cluster/datastore/aniketag/WordStylist/stableDiffusion/"



"""
    diffusion model path
    working configuration
    
    "/cluster/datastore/aniketag/WordStylist/trainedModels/authorPlusHtrBestFineTuneOnlyCTCnoMSE/models/",
    "ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt"
    "ema_ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt"
"""

modelIndx = 0

if lang == "ENG":

    authorBasePath = [
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charImage/models/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/charImage/models/models/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/Mse_only_text_condi_HiGanArchitect/models/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/CVL/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/Mse_text_Phos_condi_FromScratch/models/",
                    "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/Mse_Style_text_condi_FromScratch/models/",
                    "/cluster/datastore/aniketag/newWordStylist/WordStylist/models/Mse_Transcription_OcrPred_FromScratch/models/",      
                    "/cluster/datastore/aniketag/WordStylist/authorsModel/models/" +"/models/",
                    "/cluster/datastore/aniketag/WordStylist/regeneratedImages/models/",
                    "/cluster/datastore/aniketag/WordStylist/trainedModels/authorPlusHtrBestFineTuneOnlyCTCnoMSE/models/",
                    "/cluster/datastore/aniketag/WordStylist/authorPlusHtrBestCTCMseFromScratch/models//"][modelIndx]
elif lang == "NOR":
    authorBasePath = ["/cluster/datastore/aniketag/allData/wordStylist/models/Norwegian/Mse_Nor_text_Phos_condi_FromScratch//"][0]
    
#modelIndx,modelIndx1 = 3,3

modelIndx,modelIndx1 = 2,2

#loadPrevPath
if lang == "ENG":
    ckptModelName =[
                "ema_TextMse.pt",
                "ema_TextNoWriterMseCTCLoss.pt",
                "ema_ema_charImageNoWriter_2_qkvChange.pt",
                "ema_charImageNoWriter.pt",
                "ema_ema_charImageNoWriter_2_augMaps.pt",
                "ema_charImageNoWriter.pt",
                "ema_charImageNoWriter.pt",
                "ckpt_Mse_Image_text_condi_HiGanArchitect.pt",
                "ema_Mse_CharImage_text_condi_HiGanArchitect.pt",
                "ckpt_Mse_text_Phos_condi_FromScratch.pt",        
                "ckpt_Mse_Style_text_condi_FromScratch.pt",
                "ckpt_Mse_Transcription_OcrPred_FromScratch_1.pt",
                "ckpt.pt",
                "ckpt_Mse_text_Phos_condi_FromScratch.pt",
                "ckpt_Transcription_OcrPred_FromScratch.pt",
                "ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt",
                "ckptauthorPlusHtrBestCTCMseFromScratch.pt"][modelIndx]
elif lang == "NOR":
    ckptModelName = "/models/ckpt_temp.pt"

if lang == "ENG":
    emaModelName  = [
                "ema_TextMse.pt",
                "ema_TextNoWriterMseCTCLoss.pt",
                "ema_ema_charImageNoWriter_2_qkvChange.pt",
                "ema_charImageNoWriter.pt",
                "ema_ema_charImageNoWriter_2_augMaps.pt",
                "ema_charImageNoWriter.pt",
                 "ema_charImageNoWriter.pt",
                 "ckpt_Mse_Image_text_condi_HiGanArchitect.pt",
                 "ema_Mse_CharImage_text_condi_HiGanArchitect.pt",  
                 "ema_Mse_Style_text_condi_FromScratch.pt",
                 "ema_Transcription_OcrPred_FromScratch.pt",                 
                 "ema_ckpt.pt",
                 "ema_ckptauthorPlusHtrBestFineTuneOnlyCTCnoMSE.pt",
                 "ema_ckptauthorPlusHtrBestCTCMseFromScratch.pt"][modelIndx1]
elif lang == "NOR":
    emaModelName  = "/models/ema_temp.pt"

