
#  aniketag@hpc10:/cluster/datastore/aniketag/newHTR/icpr/icpr2/HTR-best-practices
import argparse
import logging
import sys
import os
import numpy as np
import torch.cuda
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
cudnn.benchmark = True
import pandas as pd

#from utils.iam_datasetTest import IAMDataset

from utils.iam_dataset import IAMDataset,IAMDataset1,IAMDataset2
#from utils.rimes_dataset import RimesDataset

from config import *

from models import HTRNet

from utils.auxilary_functions import affine_transformation ,accuracyCalculations

import torch.nn.functional as F
import editdistance

logging.basicConfig(
    format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[

        logging.FileHandler('./logs/htr_test2.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)


#loadPrevPath = "./model/temp_AllData.pt"

#loadPrevPath = "./temp_icpr_brakeProtocolTraing_combineDiffData_batch1.pt"

#loadPrevPath = "./model/temp_icpr_again_originalIAMSizeAndSplitBothHead_removeNonAlph1a._rnn.pt"

loadPrevPath = "./temp_icpr_protocol_training.pt"  # rnn

#loadPrevPath = "./temp_wordStylist.pt"

#loadPrevPath = "./model/temp_icpr_again_originalIAMSizeAndSplitBothHead_removeNonAlph1a._rnn.pt"
#loadPrevPath = "./temp_icpr_protocol_training.pt"
#loadPrevPath = "./temp_wordStylist.pt"

#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/Mse_text_Phos_condi_FromScratch_fulltSampling_sameWriter_shortSampling_diffWriter1_2_3_4/temp_0.06477732793522267_1465_.pt"
#loadPrevPath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/model/Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter_shortSampling_diffWriter1_2_3/temp.pt"

#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/IAM/realAachen_iam_AndSynthetic_Mse_text_Phos_condi_HtrSTN_FromScratch/temp.pt"

logging.basicConfig(format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger('HTR-Experiment::train')
logger.info('--- Running HTR Training ---')
# argument parsing
parser = argparse.ArgumentParser()
# - train arguments
parser.add_argument('--learning_rate', '-lr', type=float, default=1e-3,
                    help='lr')
parser.add_argument('--solver_type', '-st', choices=['SGD', 'Adam'], default='Adam',
                    help='Which solver type to use. Possible: SGD, Adam. Default: Adam')
parser.add_argument('--display', action='store', type=int, default=100,
                    help='The number of iterations after which to display the loss values. Default: 100')
parser.add_argument('--gpu_id', '-gpu', action='store', type=int, default='0',
                    help='The ID of the GPU to use. If not specified, training is run in CPU mode.')
parser.add_argument('--scheduler', action='store', type=str, default='mstep')
parser.add_argument('--dataset', action='store', type=str, default='IAM')
parser.add_argument('--remove_spaces', action='store_true')
parser.add_argument('--resize', action='store_true')
parser.add_argument('--head_layers', action='store', type=int, default=3)

parser.add_argument('--head_type', action='store', type=str, default='rnn')

#parser.add_argument('--head_type', action='store', type=str, default='both')

parser.add_argument('--prepImg',  type=int, default=0,help="This contains location for resized IAM images maintaining aspect ratio")
#parser.add_argument('--prepImgPath',  type=str, default=preProcessedImagesFolder,help = "This contains location for resized IAM images and uses those images")

parser.add_argument('--loadPrev', type=int, default=1,help = "loading and FineTunning/using previously trained models")
parser.add_argument('--loadPrevPath', type=str, default= loadPrevPath,help = "Path for loading and using oreviously trained models")

parser.add_argument('--destination', type=str, default="./model/",help = "location to store trained models") # 
parser.add_argument('--resultEpoch',  type=int, default=50)

parser.add_argument('--partialLoad',  type=int, default=0.01,help = "This loads partial data instead of loading all used to check running of code")

parser.add_argument('--testImageData',  type=int, default=0,help ="If u  have images with text as a name this option can help to check accuracy")
parser.add_argument('--testMode',  type=int, default=0,help = "This mode help while testing disavles saving of models")

parser.add_argument('--filterForSampleImages',  type=int, default=0,help = "This option helps to add synthetically generated extra data")
parser.add_argument('--extraLoader',  type=int, default=0,help = "This mode is there to load more than one dataloader")


#parser.add_argument('--modelSaveName',  type=str, default=modelSaveName,help = "This option helps to save model name")

# testModelName

parser.add_argument('--testModelName',  type=str, default=loadPrevPath,help = "This option helps to save model name")
parser.add_argument('--plotBoundry', default=1)

args = parser.parse_args()

print("\n\t args:",args)

gpu_id = args.gpu_id
logger.info('###########################################')

# prepare datset loader
print(args.testModelName[:-3])

# current models
# 

classes = ' _ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
#classes = '_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz '

# old models
#classes = '_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz '


print("\n\t classes =",classes)
#
#net = HTRNet(cnn_cfg, head_cfg, len(classes)+1, head=args.head_type, flattening=flattening, stn=stn)
net = HTRNet(cnn_cfg, head_cfg, 54, head=args.head_type, flattening=flattening, stn=stn)

if args.loadPrev == 1 and os.path.isfile(args.loadPrevPath):
    #net.load_state_dict(torch.load(args.loadPrevPath),strict=False)
    net.load_state_dict(torch.load(args.loadPrevPath))

    print("\n\t model at "+args.loadPrevPath+" is loaded!!!")
elif not os.path.isfile(args.loadPrevPath):
    print("No model is present at ",args.loadPrevPath)


logger.info('Loading dataset.')

if args.dataset == 'IAM':
    myDataset = IAMDataset
    
    
    if args.prepImg ==1:
        #dataset_folder = '/preprocess_words/'
        dataset_folder = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
    else:    
        
        #dataset_folder = iamImageFolder #'./words/'
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhosSidOnePlus3/"
        
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/"
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/OovAllWriters/"
        
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTestSet/"
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/Mse_text_Phos_condi_FromScratchFullSamplingOOV1/"
        
        #dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModelOOV/"
        dataset_folder = "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModelOOvDeterministicSamlling/"
        
        dataset_folder = "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/"
        
print("\n\t dataset folder is:",dataset_folder)#," 2nd folder:",dataset_folder1)
logger.info("dataset folder is:%s",dataset_folder)


aug_transforms = [lambda x: affine_transformation(x, s=.1)]


if args.dataset == 'IAM':
   
    """
    test_set = myDataset(preProcessedImagesFolder,None,None,diffusionTestFile,
                         'test', level, args,fixed_size=fixed_size, transforms=None)
    
    test_set = myDataset(dataset_folder, 'test', level, args,fixed_size=fixed_size, transforms=None)
    """
    #test_set = IAMDataset(dataset_folder, 'test', level, fixed_size=fixed_size, character_classes = classes, transforms=None)
    
    #test_set = myDataset(dataset_folder, 'test', level, fixed_size=fixed_size, transforms=None)
    
    test_set = myDataset(dataset_folder, 'train', level, fixed_size=fixed_size, transforms=None)
    
    #test_set = myDataset(dataset_folder, 'val', level, fixed_size=fixed_size, transforms=None)

    print('# testing lines ' + str(test_set.__len__()))
    logger.info("dataset folder is:%s",str(test_set.__len__()))


    #input("\n\t test dataloading complete!!!")

#classes = '_' + ''.join(classes)
#classes = ' '+ ''.join(classes)


cdict = {c:i for i,c in enumerate(classes)}
icdict = {i:c for i,c in enumerate(classes)}

# augmentation using data sampler
#train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=8)


test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=8)



# load CNN
logger.info('Preparing Net...')

if args.head_layers > 0:
    head_cfg = (head_cfg[0], args.head_layers)

head_type = args.head_type


net.cuda(args.gpu_id)


nlr = args.learning_rate

parameters = list(net.parameters())
optimizer = torch.optim.AdamW(parameters, nlr, weight_decay=0.00005)


cnt = 1
logger.info('Testing:')
#test(0)

#logger.info('Epoch %d, Iteration %d: %f', epoch, iter_idx+1, sum(closs)/len(closs))
closs = []

net.eval()
data_list = []

print("\n\t test_set:",len(test_set))
logger.info("test_set:%d",len(test_set))

accuracy = 0
missMatch = 0

from copy import deepcopy
from PIL import Image

import torch
#import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont

def save(tensor_image, names, predFull):
    # Convert tensor to a PIL image
    tensor_image = tensor_image.squeeze(0)  # Shape: [64, 256]

    # Normalize to 0-255 and convert to uint8
    tensor_image = (tensor_image - tensor_image.min()) / (tensor_image.max() - tensor_image.min())
    tensor_image = (tensor_image * 255).to(torch.uint8)

    # Convert to PIL image
    image = Image.fromarray(tensor_image.numpy(), mode='L')  # 'L' for grayscale

    # Draw vertical lines to segment the image into 32 parts and annotate predictions
    draw = ImageDraw.Draw(image)
    img_width, img_height = image.size
    segment_width = img_width // 32  # Divide the width into 32 equal parts

    for i in range(1, 32):
        x_position = i * segment_width
        draw.line([(x_position, 0), (x_position, img_height)], fill=128, width=1)

    # Annotate the predictions on the image
    font = ImageFont.load_default()  # Load a default font for annotation
    for i, char in enumerate(predFull):
        x_position = i * segment_width + segment_width // 2
        draw.text((x_position - 3, img_height - 15), char, font=font, fill=255)  # Offset for centering

    # Save the image
    image.save('/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allImages/' + names)
    print("Image saved successfully as", names)

# Example usage:
# save(tst_img, "output_image.png", "Power")
    


for iter in range(len(test_set)):
    
    """
    if iter>100:
        break
    """
    d = {}
    #tst_img, tst_transcr,tstImgName = test_set.__getitem__(np.random.randint(test_set.__len__()))
    tst_img, tst_transcr,tstImgName = test_set.__getitem__(iter)
    
    """
    if len(tst_transcr)>10:
        continue
    """
    """
    if not tst_transcr.isalpha():
        continue
    """
    #tstImgName = ""

    #print('orig:: ' + tst_transcr, file=sys.stderr)
    
    #print("\n\t tst_img.shape:",tst_img.shape)
    
    #print("\n\t tstImgName:",tstImgName)
    
    tstImgName = os.path.basename(tstImgName)
    
    with torch.no_grad():
        timg = Variable(tst_img.cuda(gpu_id)).unsqueeze(0)


        tst_o = net(timg)
        if head_type == 'both':
            tst_o = tst_o[0]

        #print("\n\r len:",len(tst_o))
        
        tdec = tst_o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
        

        tdecCopy = deepcopy(tdec)
        ttFull = [v for j, v in enumerate(tdecCopy)]
        #predFull = ''.join([icdict[t] for t in ttFull]) #.replace('_', '')

        predFull = [icdict[t] for t in ttFull]

        tt = [v for j, v in enumerate(tdec) if j == 0 or v != tdec[j - 1]]
        #print('gdec:: ' + ''.join([icdict[t] for t in tt]).replace('_', ''), file=sys.stderr)
        
        pred = ''.join([icdict[t] for t in tt]).replace('_', '')
        #print('1.orig:: ' + tst_transcr+ "\t pred:"+pred," \t " ,len(pred), " timg.shape:",timg.shape)
        #print("\n\t tdec =",tdec)
        # ["imgName","transcription","prediction"]

        if 0:
            logger.info("predFull:%s",predFull)
            logger.info("len(tdec):%d len(tdecCopy):%d",len(tdec),len(tdecCopy))
            logger.info("pred:%s",pred)

        pred= pred.replace(" ","")
        tst_transcr = tst_transcr.replace(" ","")
        d["imgName"]= tstImgName
        d["transcription"] = tst_transcr 
        d["prediction"] = pred
        #d["length"] = len(tst_transcr)
        d["fullPred"] = predFull #predFull
        #d["tdec"] = tdec
        #d["tstImgName"] = tstImgName
        data_list.append(d)

        #print("\n\t tst_transcr:",tst_transcr," pred:",pred," =",tst_transcr.replace(" ","") == pred.replace(" ",""))

        #logger.info("\n\t tst_transcr: %s, pred: %s, Match: %s", tst_transcr, pred, tst_transcr.replace(" ", "") == pred.replace(" ", ""))

        if tst_transcr.replace(" ","") == pred.replace(" ",""):
            accuracy+=1
        else:
            missMatch+=1

        df = pd.DataFrame(data_list)
        
        if iter%1000==0:
            
            #print("\n\t matched examples :",accuracy," iter:",iter," missMatch:",missMatch)
            #logger.info(" matched examples:%f iter:%d missMatch:%d",accuracy,iter,missMatch)
            
            #df.to_csv("./allresults/testResults/nov_3_2_Train.csv")
            #df.to_csv("./allresults/testResults/nov_3_2_.csv")
            pass
        #print("\n\t name:",tstImgName+".png")
        
        # Extract the most recent 'predFull' value from the DataFrame
        recent_predFull = df['fullPred'].iloc[-1]  # Assuming 'predFull' is the column name
        #print("Recent predFull:", recent_predFull)

        #save(tst_img,tst_transcr+".png",recent_predFull)

        #print("\n\t transcr:",tst_transcr," len(tst_transcr):",len(tst_transcr)," pred:",pred," len:",len(pred))

df = pd.DataFrame(data_list)

#print("\n\t head:",df.head(5))
print("\n\t matched examples :",accuracy," tot:",df.shape[0])

#df.to_csv("./allresults/testResults/nov_3_2_.csv")

#df.to_csv("./allresults/testResults/"+args.testModelName[8:-3]+"_results_icpr.csv")

#4head_1res_IamOfficialSplit_textPhos_onlyWordTrain_ShortSampling
#4head_1res_IamOfficialSplit_textPhos_onlyWordTrain
#4head_1res_IamOfficialSplit_textPhosSidOnePlus1
#4head_1res_IamOfficialSplit_textPhosSidOnePlus3
#4head_1res_IamOfficialSplit_textPhosSidOnePlus4


csvName = dataset_folder.split("/")[-2]
csvName = csvName.replace("/","")


csvName = "nov_7"

#csvName = "nov_3_2_testing"

#csvName = "temp_testing_rebuital"

df.to_csv("./allresults/testResults/"+csvName+".csv")

#df.to_csv("./allresults/testResults/Mse_text_Phos_condi_FromScratch_icpr_oov.csv")
#accuracyCalculations(df,"./allresults/testResults/realAachen_iam_AndSynthetic_Mse_text_Phos_condi_FromScratch.csv",0)


accuracyCalculations(df,"./allresults/testResults/"+csvName+".csv",0)


#accuracyCalculations("./allresults/testResults/"+args.testModelName[8:-3]+"_results_icpr.csv",0)
            
            
