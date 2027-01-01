import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image,ImageOps
from torch.utils.data import DataLoader, Dataset
import torchvision
from tqdm import tqdm
from torch import optim
import copy
import argparse
import json
from diffusers import AutoencoderKL

#from unetOriginal import UNetModel
#from unetPhosc import UNetModelPhosc

from unet2 import UNetModel #         if self.args.diffPen:1 stlyeCrossAttention

from unet2Norwegian import UNetModel

#from  unet2FFTClaudy import UNetModel

#from  ResPhoSCNetZSL.modules.datasets import phosc_dataset

import random

import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
import time
#from utils.tensorProcess import *
import random 
import pandas as pd
import shutil
from config import *
import sys
import cv2
#sys.path.append("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/")
print(os.getcwd())

print(sorted(os.listdir(os.getcwd())))

print("\n\t allfiles:",os.listdir("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/utils")," is file:",os.path.isfile("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/utils/dataGenerationConfig.py"))

try:
    from utils.dataGenerationConfigICDAR_CVL import *
except Exception as e:
    sys.path.append("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/utils/")
    from dataGenerationConfigICDAR_CVL import *
    
    
import random
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
# 
#os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
os.environ['PYTHONUNBUFFERED'] = '1'
import sys
from PIL import Image, ImageDraw
import logging

logger = logging.getLogger('')
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


"""
    styleClasses in createDataLoader 
    check authorBasePath,phosc,phosc,allInOneIndx (No of characters)
    gtPath,savePath, sidChange,fullSampling
"""

transforms1 = torchvision.transforms.Compose([torchvision.transforms.RandomRotation(degrees=(2, 2)),])



#MAX_CHARS = 
OUTPUT_MAX_LEN = MAX_CHARS #+ 2  # <GO>+groundtruth+<END>

#c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'

if lang == "ENG":
    c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'
elif lang == "NOR":
    c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅabcdefghijklmnopqrstuvwxyzæøå'
elif lang == "GerEng":
    c_classes = '_Only thewigsofrcvdampbkuq.A-210xT5\'MDL,RYHJ"ISPWENj&BC93VGFKz();#:!7U64Q8?+*ZX/%äöüæøïåòóÆØ'

c_classes = '_Only thewigsofrcvdampbkuq.A-210xT5\'MDL,RYHJ"ISPWENj&BC93VGFKz();#:!7U64Q8?+*ZX/%äöüæøïåòóÆØ'
#c_classes = '_Only thewigsofrcvdampbkuq.A-210xT5\'MDL,RYHJ"ISPWENj&BC93VGFKz();#:!7U64Q8?+*ZX/%'

ocr_classes = c_classes

cdict = {c:i for i,c in enumerate(c_classes)}
icdict = {i:c for i,c in enumerate(c_classes)}

cdict_ocr = {c:i for i,c in enumerate(ocr_classes)}
icdict_ocr = {i:c for i,c in enumerate(ocr_classes)}


def dump_images(imgNames,tensor, output_dir):
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Denormalize the tensor and convert to PIL images
    denorm = transforms.Normalize((-1, -1, -1), (2, 2, 2))
    tensor = denorm(tensor)
    images = [transforms.ToPILImage()(img.clamp(0, 1)) for img in tensor]
    
    #modified_tensors = [] #images.clone()
    for i, img in enumerate(images):
        #print("\n\t PIL img.shape:",len(img.getbands()))

        draw = ImageDraw.Draw(img)
        width, height = img.size
        num_lines = random.randint(10, 20)  # Random number of lines between 10 and 20
        for _ in range(num_lines):
            x = random.randint(0, width)  # Random x-coordinate
            draw.line([(x, 0), (x, height)], fill=(255,), width=6)  # Draw white line
        nm = imgNames[i]
        img_path = os.path.join(output_dir, f"{nm}_{i}.png")
        
        img = img.convert("RGB")
        #img.save(img_path)
        
        # Convert the modified PIL image back to a tensor and append it to the list
        img = transforms.ToTensor()(img)
        #print("\n\t tensor img.shape:",img.shape)
        
        #modified_tensors.append(modified_tensor)
    
    return img #modified_tensors


def print_time(seconds):
    seconds = seconds % (24 * 3600)
    hour = seconds // 3600
    seconds %= 3600
    minutes = seconds // 60
    seconds %= 60
    return "%d:%02d:%02d" % (hour, minutes, seconds)

def setup_logging(args):
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(os.path.join(args.save_path, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.save_path, 'images'), exist_ok=True)

### Borrowed from GANwriting ###
def label_padding(labels, num_tokens):
    
    #print("\n\t labels:",labels)
    #print("\n\t letter2index:",letter2index)
    new_label_len = []
    ll = [letter2index[i] for i in labels]
    new_label_len.append(len(ll) + 2)
    ll = np.array(ll) + num_tokens
    ll = list(ll)
    #ll = [tokens["GO_TOKEN"]] + ll + [tokens["END_TOKEN"]]
    num = OUTPUT_MAX_LEN - len(ll)
    if not num == 0:
        ll.extend([tokens["PAD_TOKEN"]] * num)  # replace PAD_TOKEN
    return ll


def labelDictionary():
    
    print("\n\t c_classes in labelDictionary:",c_classes)
    
    labels = list(c_classes)
    letter2index = {label: n for n, label in enumerate(labels)}
    # create json object from dictionary if you want to save writer ids
    json_dict_l = json.dumps(letter2index)
    l = open("letter2index.json","w")
    l.write(json_dict_l)
    l.close()
    index2letter = {v: k for k, v in letter2index.items()}
    json_dict_i = json.dumps(index2letter)
    l = open("index2letter.json","w")
    l.write(json_dict_i)
    l.close()
    return len(labels), letter2index, index2letter

char_classes, letter2index, index2letter = labelDictionary()

print("\n\t letter2index:",letter2index)
print("\n\t index2letter:",index2letter)


tok = False
if not tok:
    tokens = {"PAD_TOKEN": 52}
else:
    tokens = {"GO_TOKEN": 52, "END_TOKEN": 53, "PAD_TOKEN": 54}
num_tokens = len(tokens.keys())
print('num_tokens:', num_tokens)


print('num of character classes', char_classes)
vocab_size = char_classes + num_tokens


def save_images(dumpPath,images, path, args, **kwargs):
    grid = torchvision.utils.make_grid(images, **kwargs)
    if args.latent == True:
        im = torchvision.transforms.ToPILImage()(grid)
    else:
        ndarr = ndarrgrid.permute(1, 2, 0).to('cpu').numpy()
        im = Image.fromarray()
    
    #print("\n\t saving image:",path)
        
    im.save(path)
    return im


import matplotlib.pyplot as plt
import numpy as np
import torch

def save_Attention(writeImgName,txt, tempIndx, currImg, attn1, attn2, attn3, dumpPath, images, path, args, **kwargs):

    mapPath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/maps/"
    #print("\n\t attention visualization attn3.shape:", attn3.shape, " sampled_ema_image.shape:", currImg.size)
    BS = attn3.shape[0]
    noChars = attn3.shape[-1]

    """
        for all characters
    """

    for charIndx in range(noChars):

        """
            for each image in batch
        """

        # Save attention map for all three attention layers
        for attn_idx, currAttn in enumerate([attn1, attn2, attn3]):
            currCharAttn = currAttn[:, :, :, charIndx]
            #print(f"\n\t charIndx: {charIndx}, currCharAttn.shape: {currCharAttn.shape}, attention layer: {attn_idx}")

            currAttnImg = currCharAttn[tempIndx, :, :]
            currImg_np = np.array(currImg)  # Convert PIL image to numpy array

            # Normalize the attention map
            currAttnImg = (currAttnImg - currAttnImg.min()) / (currAttnImg.max() - currAttnImg.min())

            currAttnImg = currAttnImg.cpu().detach().numpy()

            # Create a heatmap of the attention map
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(currImg_np)
            ax.imshow(currAttnImg, cmap='inferno', alpha=0.5)
            try:
                ax.set_title(f"Attention Map for Character {txt[charIndx]} (Layer {attn_idx + 1})")
            except Exception as e:
                ax.set_title(f"Attention Map for Character {charIndx} (Layer {attn_idx + 1})")

                pass
            ax.axis('off')

            # Save the attention map visualization
            try:
                plt.savefig(f"{mapPath}/{writeImgName}_{txt}_{charIndx}_{txt[charIndx]}_layer_{attn_idx + 1}.png")
            except Exception as e:
                plt.savefig(f"{mapPath}/{writeImgName}_{txt}_{charIndx}_{txt}_layer_{attn_idx + 1}.png")

            plt.close()
            
            if len(txt) == charIndx:
                break


def save_Attention2(txt,tempIndx,currImg,attn1,attn2,attn3,dumpPath,images, path, args, **kwargs):
    
    mapPath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/maps/"
    #print("\n\t attention visualization attn3.shape:",attn3.shape," sampled_ema_image.shape:",currImg.size)
    BS = attn3.shape[0]
    noChars = attn3.shape[-1]
    
    """
        for all characters
    """
    
    for charIndx in range(noChars):
        
        """
            for each image in batch
        """
        
        currCharAttn = attn3[:,:,:,charIndx] 
        #print("\n\t charIndx:",charIndx," currCharAttn.shape:",currCharAttn.shape)
        
        currAttnImg = currCharAttn[tempIndx,:,:] 
        #currImg = sampled_ema_image[imgNo,:,:]
        
        currImg_np = np.array(currImg)  # Convert PIL image to numpy array
        
        currAttnImg = currAttnImg.cpu().detach().numpy()
        #print("\n\t\t currAttnImg=",currAttnImg.shape," currImg.shape =",currImg.size," currImg.dtype =",type(currImg))
        
        #currImg_np = np.array(currImg)  # Convert PIL image to numpy array

        # currAttnImg= torch.Size([64, 256])  currImg.shape = (256, 64)
                
                
        # Normalize the attention map
        currAttnImg = (currAttnImg - currAttnImg.min()) / (currAttnImg.max() - currAttnImg.min())

        # Create a heatmap of the attention map
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(currImg_np)
        ax.imshow(currAttnImg, cmap='inferno', alpha=0.5)
        try:
            ax.set_title(f"Attention Map for Character {txt[charIndx]}")
        except Exception as e:
            ax.set_title(f"Attention Map for Character {charIndx}")

            pass
        ax.axis('off')

        # Save the attention map visualization
        try:
            plt.savefig(f"{mapPath}/attention_map_char_{txt}_{charIndx}_{txt[charIndx]}.png")
        except Exception as e:
            plt.savefig(f"{mapPath}/attention_map_char_{txt}_{charIndx}_{txt}.png")

        plt.close()
                


import matplotlib.pyplot as plt
import numpy as np

def save_Attention1(txt, tempIndx, currImg, attn1, attn2, attn3, dumpPath, images, path, args, **kwargs):

    mapPath = "/cluster/datastore/aniketag/newWordStylist/WordStylist/maps/"
    print("\n\t attention visualization attn3.shape:", attn3.shape, " sampled_ema_image.shape:", currImg.size)
    BS = attn3.shape[0]
    noChars = attn3.shape[-1]

    """
        for all characters
    """

    for charIndx in range(noChars):

        """
            for each image in batch
        """

        currCharAttn = attn3[:, :, :, charIndx]
        #print("\n\t charIndx:", charIndx, " currCharAttn.shape:", currCharAttn.shape)

        currAttnImg = currCharAttn[tempIndx, :, :]
        currImg_np = np.array(currImg)  # Convert PIL image to numpy array

        # Normalize the attention map
        currAttnImg = (currAttnImg - currAttnImg.min()) / (currAttnImg.max() - currAttnImg.min())
        currAttnImg = currAttnImg.cpu().detach().numpy()  

        currAttnImgCopy = currAttnImg
        # Get indices of top 5 and next 5 attention values
        top_indices = np.argsort(currAttnImgCopy.flatten())[-30:]
        top5_indices = top_indices[-15:]
        next5_indices = top_indices[:-15]

        # Create new attention map with different colors
        new_attn_img = np.zeros_like(currAttnImg.flatten())
        new_attn_img[top5_indices] = 1  # Dark red
        new_attn_img[next5_indices] = 0.5  # Dark blue

        new_attn_img = new_attn_img.reshape(currAttnImg.shape)

        # Create a heatmap of the attention map
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(currImg_np)
        ax.imshow(new_attn_img*255, cmap='coolwarm', alpha=0.5)
        try:
            ax.set_title(f"Attention Map for Character {txt[charIndx]}")
        except Exception as e:
            ax.set_title(f"Attention Map for Character {charIndx}")
            pass
        
        ax.axis('off')

        # Save the attention map visualization
        try:
            plt.savefig(f"{mapPath}/attention_map_char_{txt}_{charIndx}_{txt[charIndx]}.png")
        except Exception as e:
            plt.savefig(f"{mapPath}/attention_map_char_{txt}_{charIndx}_{txt}.png")

        plt.close()


def createDataLoader(args,transforms):
    
    allowedCrops = dict()

    #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"
    dumpBasePath = dumpPath
    #print("\n\t scanning folder for images:",dumpBasePath+split+batchFolder)
    
    os.makedirs(dumpBasePath,exist_ok=True) 
     
    if 1:#os.path.isdir(dumpBasePath+split+batchFolder):
        # "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet5/"
        #genAcceptImageList = os.listdir("//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/") #os.listdir(dumpBasePath+split+batchFolder)
        #Mse_Image_text_condi_HiGanArchitect


        if not os.path.isdir(dumpPath):
            os.mkdir(dumpPath)

        genAcceptImageList = os.listdir(dumpPath) 
        
        for nmImage in genAcceptImageList:
            
            nmImage = nmImage.split("png")[0]+'png'#+'.png'
            
            #nmImage = nmImage.split("_")[:3]
            #nmImage = "_".join(nmImage)
            
            #nmImage = nmImage.join(nmImage.split('_')[:-2])
            
            
            #print("\n\t nmImage =",nmImage)
            
            allowedCrops[nmImage] = 1 
            #exit()
        
    print("\n\t No of images already generated :",len(allowedCrops))
    #print("\n\t No of images already generated :",list(allowedCrops)[:5])

    allowed = dict()        
    with open("./logs/allLogsICDAR/cvl_keys_output.txt", 'r') as f:
        allowed_train_data = f.readlines()
   
    # Populate the dictionary
    for line in allowed_train_data:
        key = line.strip()+".tif"  # Remove any leading/trailing whitespace, including newline
        allowed[key] = None  # Assign a default value (e.g., None) for each key

    # Print the number of keys and a few of them to verify
    print("\n\t Number of keys in allowed dictionary:", len(allowed))        
    
   
    with open(args.gt_train, 'r') as f:
        train_data = f.readlines()
        train_data = [i.strip().split(' ') for i in train_data]
        
        if args.partialLoad:
            train_data_len = int(len(train_data)*args.partialLoad)
            train_data = train_data[:train_data_len]
            
            print("\n\t train_data_len =",len(train_data))

        wr_dict = {}
        full_dict = {}
        image_wr_dict = {}
        img_word_dict = {}
        writerImageDict = {}
        wr_index = 0
        idx = 0
        maxWordLen = 0
        for indx,i in enumerate(train_data):
            
            #print("\n\t 1.i:",i)
            
            s_id = i[0].split(',')[0]
            #image = i[0].split(',')[1] + '.png'
            
            if args.lang == "GerEng":
                image = i[0].split(',')[1] + '.tif'
            else:
                image = i[0].split(',')[1]+ '.png'
            
            #print("\n\t 1.i:",i," image:",image)

            if not image in allowed:
                continue
            
            transcription = i[1]
            
            if "ä" in transcription or "ö" in transcription or "ü" in transcription or "æ" in transcription or "ø" in transcription or "ï" in transcription or "å" in transcription or "ò" in transcription or "ó" in transcription or "Æ" in transcription or "Ø" in transcription:    
                continue

            
            #print(s_id)
            full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
            image_wr_dict[image] = s_id
            img_word_dict[image] = transcription
            idx += 1
            if s_id not in wr_dict.keys():
                wr_dict[s_id] = wr_index
                wr_index += 1
                
            maxWordLen = max(maxWordLen,len(transcription))
            
            if s_id in writerImageDict:
                writerImageDict[s_id].append(image)
            else:
                writerImageDict[s_id] = list()
                writerImageDict[s_id].append(image)
        
        """
        logger.info("maxWordLen:%s total record:%s",maxWordLen,i)
        print('number of train writer styles', len(wr_dict))
        """
        style_classes= 283 #339 #len(wr_dict)
        logger.info("maxWordLen:%s total record:%s writerImageDict:%d",maxWordLen,idx,len(writerImageDict.keys()))
        
        print("\n\t maxWordLen:",maxWordLen,"\t total record:",idx," len(writerImageDict.keys()):",len(writerImageDict.keys()))
        
        print('\n\t number of train writer styles:', len(wr_dict)," style_classes=",style_classes)
        
        #style_classes=len(wr_dict)
        
        print("\n\t image_wr_dict:",list(image_wr_dict.keys())[:5])

    
    #print("\n\t i:",i," length:",len(wr_dict)," \t indx:",indx," \t leN:",len(full_dict))
    # create json object from dictionary if you want to save writer ids
    
    json_dict = json.dumps(wr_dict)
    f = open("writers_dict_train.json","w")
    f.write(json_dict)
    f.close()
    
    skippedImages = 0
    
    #                (full_dict, image_path,writerImageDict, writer_dict,image_wr_dict, args
    train_ds = IAMDataset(full_dict, args.iam_path,writerImageDict,wr_dict,image_wr_dict, args) #, transforms=transforms)

    #train_ds = IAMDataset(full_dict, args.iam_path, wr_dict,image_wr_dict, args, transforms=transforms)
    
    print("\n\t train_ds total =",len(train_ds)," \t skippedImages:",skippedImages," \n\t len full_dict:",len(full_dict))
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    
    return train_loader,style_classes,wr_dict,full_dict,image_wr_dict,img_word_dict

# /cluster/datastore/aniketag/WordStylist

def callOCR(net,image):

    decodeOutput = []
    
    
    #print("\n\t image.device:",image.device," net device:",net.parameters().__next__().device," image.shape:",image.shape)
    with torch.no_grad():
        o = net(image[:,0,:,:].unsqueeze(1).to(image.device))

        if head_type == 'both':
            o = o[0]

        #print("\n\t o:",o.shape," image.shape:",image.shape)
    
        tdec = o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
        # icdict_ocr
    for indx,tdec1 in enumerate(tdec):
        tt = [v for j, v in enumerate(tdec1) if j == 0 or v != tdec1[j - 1]]
        #print("\n\t tdec =:",tt)
        dec_transcr = ''.join([icdict_ocr[t] for t in tt]).replace('_', '')
        dec_transcr = dec_transcr.strip()
        #print("\n\t dec_transcr:",dec_transcr,"\t actual trans:",wordLabel[indx])
        decodeOutput.append(dec_transcr)
        
    return o,decodeOutput


class EMA:
    '''
    EMA is used to stabilize the training process of diffusion models by 
    computing a moving average of the parameters, which can help to reduce 
    the noise in the gradients and improve the performance of the model.
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())



class IAMDataset(Dataset):
    
    #  IAMDataset(full_dict, args.iam_path,writerImageDict, wr_dict, args, transforms=transforms)

    def __init__(self, full_dict, image_path,writerImageDict, writer_dict,image_wr_dict, args):

        self.args = args
        self.data_dict = full_dict
        self.image_path = image_path
        self.writer_dict = writer_dict
        self.image_wr_dict = image_wr_dict
        #self.transforms = transforms
        self.output_max_len = OUTPUT_MAX_LEN
        self.max_len = MAX_CHARS
        self.writerImageDict = writerImageDict
        #self.writerStyleDict = writerStyleDict

        self.writerStyleDict = dict()
                    
        #self.writerStyleDict["writerID"] = [] # this decides for which wri
        
        #print("\n\t all keys:",self.writerImageDict.keys())
        
        self.n_samples_per_class = 16
        self.full_dict = full_dict
        self.indices = list(full_dict.keys())
        self.writerStyleImagePath = None #"/cluster/datastore/aniketag/allData/wordStylist/writerStyleImages.pkl"
        #print("\n\t self.indices =",self.indices)
        if 0:#not os.path.isfile(self.writerStyleImagePath):
            for idx in self.indices:
                new_style_images,style_paths = self.get_style_ref(self.data_dict[self.indices[idx]]['s_id'])
     
            with open(self.writerStyleImagePath, 'wb') as f:
                pickle.dump(self.writerStyleDict, f)
                print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
        else:
            if 0:
                with open(self.writerStyleImagePath, 'rb') as f:
                    self.writerStyleDict = pickle.load(f)
                    print(f"writerStyleDict successfully loaded from {self.writerStyleImagePath}")
            
            
        #### STYLE ####

        self.writerStyleEmb = dict()
        
        if 0:
            self.feature_extractor = ImageEncoder(model_name='mobilenetv2_100', num_classes=1000, pretrained=True, trainable=False)
            #state_dict = torch.load("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/models/iam_style_diffusionpen_triplet.pth", map_location=args.device)
            #model_dict = feature_extractor.state_dict()

            state_dict = torch.load("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/models/iam_style_diffusionpen_triplet.pth", map_location=args.device)
            model_dict = self.feature_extractor.state_dict()
            state_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(state_dict)
            self.feature_extractor.load_state_dict(model_dict)

            #self.feature_extractor.load_state_dict(torch.load("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/models/iam_style_diffusionpen_triplet.pth", map_location=self.args.device))
            #feature_extractor = DataParallel(feature_extractor, device_ids=device_ids)
            self.feature_extractor = self.feature_extractor.to(self.args.device)
            self.feature_extractor.requires_grad_(False)
            self.feature_extractor.eval()
            print("\n\t feature_extractor loaded!!!")
            logger.info("\n\t feature extractor loaded!!!")
        
        
            logger.info("calling writer feature extractor:%d",len(self.indices))
            for idx in self.indices:
                #logger.info("sid call:%s",self.data_dict[self.indices[idx]]['s_id'])
                new_style_images,style_paths = self.get_style_ref(self.data_dict[self.indices[idx]]['s_id'])

        
            """
            with open("/cluster/datastore/aniketag/allData/wordStylist/writerStyleEmb.pkl", 'wb') as f:
                pickle.dump(self.writerStyleEmb, f)
                print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
                print("\n\r records:",len(self.writerStyleEmb.keys()))
            """
        
        if 1:#self.args.diffPen:
            # /global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/CVL
            ## writer classifier mobilenetv2 emb (320,16)
            #globalStylePath

            #with open("//cluster/datastore/aniketag/allData/CVL/cropWriterStyleEmbMobilenetV2CVL.pkl", 'rb') as f:

            with open(self.args.globalStylePath, 'rb') as f:

                self.writerStyleEmb = pickle.load(f)
                #print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
                print("\n\r records image styles:",len(self.writerStyleEmb.keys()))

        self.latentPath1 = self.args.vaeFromDictPath #"/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3.pkl"
        self.latentPath2 = None #"/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3OnlyChar.pkl"
        #self.vaeDictPath = "/cluster/datastore/aniketag/allData/wordStylist/oneDMData_4.pkl"
        
        if 0:#(self.args.vaeFromDict==1 and os.path.isfile(self.vaeDictPath)):
        
            print("\n\t reading  from the path:",self.vaeDictPath)
            with open(self.vaeDictPath,"rb") as f:
                self.imageTesorDict1 = pickle.load(f)        
                                
            self.imageTesorkeys1 = self.imageTesorDict1.keys()
            
            print("\n\t original word latent keys:",len(self.imageTesorkeys1))

        # /home/aniketag/Documents/phd/TensorFlow-2.x-YOLOv3_simula/Handwriting-1-master/PapersReimplementations/newWordStylist/font/FontDiffuser/src/modules/style_encoder.py
        if 1:

            if (os.path.isfile(self.latentPath1)):
            
                print("\n\t reading imageWordCVLVae.pkl from the path:",self.latentPath1)
                with open(self.latentPath1,"rb") as f:
                    self.imageTesorDict1 = pickle.load(f)        
                                    
                self.imageTesorkeys1 = self.imageTesorDict1.keys()
                
                print("\n\t original word latent keys:",len(self.imageTesorkeys1))

                self.writerStyleEmbKeys1 = self.writerStyleEmb.keys()

                self.writerStyleEmbKeys11 = [key+".tif" for key in self.writerStyleEmbKeys1]
                
                #print("\n\t original word latent keys:",len(self.imageTesorkeys1))
                #print("\n\t few image names:",list(self.imageTesorkeys1)[:5])
                
                common_keys = set(self.imageTesorkeys1) & set(self.writerStyleEmbKeys11)
                keys_only_in_imageTesorkeys1 = set(self.imageTesorkeys1) - set(self.writerStyleEmbKeys11)

                #print("\n\t keys_only_in_imageTesorkeys1 =",len(keys_only_in_imageTesorkeys1))
                #logger.info("keys_only_in_imageTesorkeys1 =%d",len(keys_only_in_imageTesorkeys1))
                
                removeKeys = [remKey for remKey in keys_only_in_imageTesorkeys1]
                
                #print("\n\t Number of common keys:", len(common_keys)," remove keys:",len(removeKeys))
                #logger.info("Number of common keys between sets:%d removeKeys:%d",len(common_keys),len(removeKeys))
                #print("\n\t Few common keys:", list(common_keys)[:5])                
                
                # Write all keys to a text file
                
                if 0:
                    output_file_path = "./allLogsICDAR/keys_output2.txt"  # Specify the desired output file name
                    with open(output_file_path, "w") as output_file:
                        for key in self.imageTesorkeys1:
                            output_file.write(f"{key}\n")

                #print(f"\n\t All keys have been written to {output_file_path}")
                                
                self.imageTesorDict1 = {key: value for key, value in self.imageTesorDict1.items() if key not in removeKeys}

                # Step 3: Print the updated dictionary information
                #print("\n\t 1.Updated number of keys in imageTesorDict1:", len(self.imageTesorDict1))
                #logger.info("1.Updated number of keys in imageTesorDict1:%d",len(self.imageTesorDict1))


    def __len__(self):
        return len(self.indices)
    

    def createStyleDict(self):
        
        indices = list(self.full_dict.keys())
        
        if not os.path.isfile(self.writerStyleImagePath):
            for idx in len(indices):
                new_style_images,style_paths = self.get_style_ref(self.data_dict[indices[idx]]['s_id'])
     
            with open(self.writerStyleImagePath, 'wb') as f:
                pickle.dump(self.writerStyleDict, f)
                print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
        else:
            if 0:
                with open(self.writerStyleImagePath, 'rb') as f:
                    self.writerStyleDict = pickle.load(f)
                    print(f"writerStyleDict successfully loaded from {self.writerStyleImagePath}")

            
    def get_style_ref(self, wr_id,styleCropName):#,styleCropName
        #print("\n\t wr_id:",wr_id," styleCropName:",styleCropName)
        #logger.info(" wr_id:%d styleCropName:%s",int(wr_id),styleCropName)
        #print("\n\t self.style_path:",self.style_path," wr_id:",wr_id," is dir:",os.path.isdir((os.path.join(self.style_path, wr_id))))
        
        style_list = self.writerImageDict[wr_id] #os.listdir(os.path.join(self.style_path, wr_id))
        
        if not wr_id in self.writerStyleDict:
            
            if 1:#len(self.writerStyleDict.keys()) ==0:
                logger.info("\n\t No of writers in writerStyleDict:%d",len(self.writerStyleDict.keys()))
            
            #logger.info(" creating dict for writer %s",wr_id)
            tempDict = dict()
            allStyle_paths = [os.path.join(self.image_path,path) for path in style_list]
            style_images = [cv2.imread(path, flags=0) for path in allStyle_paths]
            
            for imgNo,styImg  in enumerate(style_images):
                tempDict[style_list[imgNo]] = styImg

            #logger.info(" images for writer %s %d",wr_id,len(tempDict.keys()))

            self.writerStyleDict[wr_id] = tempDict

        if not wr_id in self.writerStyleEmb:
        #                 full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}

            allStyle_paths = [os.path.join(self.image_path,path) for path in style_list]
            style_images = [cv2.imread(path) for path in allStyle_paths]
            
            for imgNo,styImg  in enumerate(style_images):
                                
                name = os.path.basename(allStyle_paths[imgNo])
                                
                if 0:#imgNo%1000==0 :#and imgNo>0
                    #logger.info(" 1.styImg:%s",styImg.shape)
                    #logger.info(" imgNo:%d name:%s dictSize:%d emb:%d",imgNo,name,len(self.writerStyleEmb.keys()),len(emb))

                    logger.info(" imgNo:%d name:%s dictSize:%d",imgNo,name,len(self.writerStyleEmb.keys()))

                #tempDict[style_list[imgNo]] = styImg
                styImgClone = torch.from_numpy(styImg)
                styImgClone = styImgClone.unsqueeze(0)
                styImgClone = styImgClone.permute(0,3,1,2)
                styImgClone = styImgClone.float() / 255.0
                styImgClone = styImgClone #.to(self.args.device)
                # 1.styImgClone:torch.Size([1, 64, 256, 3])
                #logger.info(" 1.styImgClone:%s",styImgClone.shape) # 
                """
                emb = self.feature_extractor(styImgClone)
                self.writerStyleEmb[name] = emb
            
                if imgNo%1000==0:
                    logger.info("emb.shape:%s",emb.shape)
                """
        if self.args.diffPen:
            style_index = random.sample(range(len(style_list)), 5) # anchor and positive
        else:
            style_index = random.sample(range(len(style_list)), 2) # anchor and positive

        style_paths = [os.path.join(self.image_path, style_list[index]) for index in style_index]
        
        #print("\n\t style_paths =",style_paths)
        #logger.info("style_paths:%s",style_paths)

        if self.args.sameStyleCrop ==1:
            styleImgPath = style_paths[0]
            currStyleCropName = os.path.basename(styleImgPath)
            styleImgPath = styleImgPath.replace(currStyleCropName,styleCropName)
            style_paths[0] = styleImgPath
            
            #logger.info("replaced style_paths[0]:%s styleCropName:%s currStyleCropName:%s",style_paths[0],styleCropName,currStyleCropName)
            
        if 1:
            """
            style_images = [cv2.imread(os.path.join(self.image_path, wr_id, style_list[index]), flags=0)
                            for index in style_index]
            """
            
            if wr_id in self.writerStyleDict:
                tempDict = self.writerStyleDict[wr_id]
    
                    
            style_imagesTemp = [tempDict[os.path.basename(path)] for path in style_paths]
            
            if self.args.diffPen:
                style_images = style_imagesTemp
            else:
                style_images = [style_imagesTemp[0]]
    
            if 0:
                style_images = [cv2.imread(path, flags=0) for path in style_paths]
            
            #logger.info("2.style_images:%s",style_images[0].shape)
            #print("\n\t 2.style_images",style_images[0].shape," len:",len(style_images))
            #logger.info(" 2.style_images:%s len:%d",style_images[0].shape,len(style_images))


        height = style_images[0].shape[0]
        #assert height == style_images[1].shape[0], 'the heights of style images are not consistent'
        max_w = style_images[0].shape[1]#max([style_image.shape[1] for style_image in style_images])
        
        '''style images'''
        style_images = [style_image/255.0 for style_image in style_images]
        
        if self.args.diffPen:
            new_style_images = np.ones([5, height, max_w], dtype=np.float32)

            new_style_images[0, :, :style_images[0].shape[1]] = style_images[0]
            new_style_images[1, :, :style_images[0].shape[1]] = style_images[1]
            new_style_images[2, :, :style_images[0].shape[1]] = style_images[2]
            new_style_images[3, :, :style_images[0].shape[1]] = style_images[3]
            new_style_images[4, :, :style_images[0].shape[1]] = style_images[4]
            
        else:
            new_style_images = np.ones([1, height, max_w], dtype=np.float32)
            new_style_images[0, :, :style_images[0].shape[1]] = style_images[0]
        #new_style_images[1, :, :style_images[1].shape[1]] = style_images[1]
            
        return new_style_images,style_paths


    def getStyleImgNames(self, wr_id,styleCropName):

        style_list = self.writerImageDict[wr_id]
        if self.args.diffPen:
            style_index = random.sample(range(len(style_list)), 5) # anchor and positive
        else:
            style_index = random.sample(range(len(style_list)), 2) # anchor and positive

        style_paths = [style_list[index].split(".png")[0] for index in style_index]
        
        #print("\n\t 1.style_paths:",style_paths[:5])
        #logger.info("1.style_paths:%s",style_paths[:5])

        #print("\n\t 1.style_paths:",len(style_paths))
        #logger.info("1.style_paths:%s",len(style_paths))
        
        if self.args.sameStyleCrop==1:
            style_paths[0] = styleCropName
            sameStyleCropEmb = [self.writerStyleEmb[imgName.split(".png")[0]] for imgName in style_paths][0]
            
            #logger.info(" sameStyleCropEmb:%s",sameStyleCropEmb.shape)
            
            sameStyleCropEmb = sameStyleCropEmb.requires_grad_(False)
            
        else:
            sameStyleCropEmb  = None 
            
        style_paths = [imgName.split(".tif")[0] for imgName in style_paths]
        
        #print("\n\t 2.style_paths:",style_paths[:5])
        #logger.info("2.style_paths:%s",style_paths[:5])

        #print("\n\t 2.style_paths:",len(style_paths))
        #logger.info("2.style_paths:%s",len(style_paths))

        
        #logger.info("1.style_paths:%s",style_paths)
        allStyleImages = torch.stack([self.writerStyleEmb[imgName] for imgName in style_paths])

        #print("\n\t len(allStyleImages) =",len(allStyleImages))
        
        with torch.no_grad():
            allStyImgAvg = torch.mean(allStyleImages,dim=0)
    
        #allStyImgAvg = allStyImgAvg.requires_grad_(False)
        
        if self.args.contextStyler:
            return style_paths,allStyleImages ,allStyImgAvg,sameStyleCropEmb
        else:
            
            #print("\n\t allStyleImages.shape:=",allStyleImages.shape)

            return style_paths,allStyleImages ,allStyImgAvg
        

    def __getitem__(self, idx):
        image_name = self.data_dict[self.indices[idx]]['image']
        
        #wr_id2 = int(self.image_wr_dict[image_name])

        
        label = self.data_dict[self.indices[idx]]['label']
        wr_id = self.data_dict[self.indices[idx]]['s_id']
        wr_id = torch.tensor(self.writer_dict[wr_id]).to(torch.int64)
        img_path = os.path.join(self.image_path, image_name)
        # /cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/config.py
        #logger.info(" image_name:%s label:%s",image_name,label)
        
        if self.args.vaeFromDict ==1:
                            
            try:
                imageGlyphDict  = self.imageTesorDict1[image_name]
            except Exception as e:
                imageGlyphDict = self.imageTesorDict2[image_name]
                
            try:
                image = imageGlyphDict["images"]
            except Exception as e:
                
                try:
                    image = imageGlyphDict["image_vae"]
                except Exception as e2:
                    print("\n\t ",imageGlyphDict.keys(),image_name)
                    logger.info("keys:%s image_name:%s",imageGlyphDict.keys(),image_name," e2:",e2)

            if self.args.sameStyleCrop==1:
                styleCropName = image_name 
                style_paths,allStyleImages,allStyImgAvg,sameStyleCropEmb = self.getStyleImgNames(self.data_dict[self.indices[idx]]['s_id'],styleCropName)

            else:
                styleCropName = None#image_name
                style_paths,allStyleImages,allStyImgAvg = self.getStyleImgNames(self.data_dict[self.indices[idx]]['s_id'],styleCropName)

            #new_style_images,_ = self.get_style_ref(self.data_dict[self.indices[idx]]['s_id'],styleCropName)
            #print("\n\t style_paths =",style_paths)
            #print("\n\t 2.style_images",new_style_images[0].shape," ",new_style_images[1].shape," len:::",len(new_style_images))
            #print("\n\t style_paths =",len(style_paths))
            #logger.info("\n\t 2.style_images:%s %s",new_style_images[0].shape,new_style_images[1].shape)
        else:        
            #logger.info("path:%s",img_path)
            print("\n\t img_path:",img_path)
            image = Image.open(img_path).convert('RGB')
            image = self.transforms(image)
        
        image = image.squeeze()
        
        word_embedding = label_padding(label, num_tokens) 
        word_embedding = np.array(word_embedding, dtype="int64")
        word_embedding = torch.from_numpy(word_embedding).long()    
                
        #new_style_images = torch.from_numpy(new_style_images).to(torch.float32) # [2, h , w] achor and positive

        #print("\n\t allStyleImages[0].shape:",allStyleImages[0].shape," type:",type(allStyleImages))
        
        with torch.no_grad():
            # Assuming allStyleImages is created here
            allStyleImages = [img.detach() if img.requires_grad else img for img in allStyleImages]
            allStyImgAvg = allStyImgAvg.detach()

        if self.args.sameStyleCrop==1:
            return image, word_embedding, wr_id,style_paths ,allStyleImages,allStyImgAvg,sameStyleCropEmb # new_style_images,
        else:
            #return image, word_embedding, wr_id,style_paths ,allStyleImages,allStyImgAvg
            return image_name,image,label, word_embedding, wr_id,style_paths ,allStyleImages,allStyImgAvg

        
class Diffusion:
    def __init__(self, noise_steps=600, beta_start=1e-4, beta_end=0.02, img_size=(64, 128), args=None):
        self.noise_steps = 600 #noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.beta = self.prepare_noise_schedule().to(args.device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        self.img_size = img_size
        self.device = args.device
        self.args = args
        
        self.imgDiffFeatures = dict() # this is to store mid level features
        
    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))
        #return torch.randint(low=299, high=300, size=(n,))

    

    def sampling3(self,epoch,x_t,textWord,s_id,allStyImgAvg, model, vae,emaOld,noiseInput, n, x_text, labels, args, mix_rate=None, cfg_scale=3):
        
        modelCall = 0
        
        #print("\n\t 1.words:",x_text)
        if emaOld==1:
            model = None #model1
        
        noise_dict = {}#collections.defaultdict(list)
        model.eval()
        tensor_list = []
        all_noises = []
        allX = []  # predicted images
        allT = []  # original        
        
        allImages = []
        #if mix_rate is not None:
         #   print('mix rate', mix_rate)
         
         
        # Load the noise dictionary if it exists
        try:
            noise_dict = {}
            #noise_dict = torch.load('noise_dict.pt')
        except FileNotFoundError:
            noise_dict = {}
         
        
        with torch.no_grad():
            
            if len(x_text)>1:
                x_text = list(x_text)
            else:
                x_text = [x_text]*n

            for word in textWord:
                transcript = label_padding(word, num_tokens) #self.transform_text(transcript)
                word_embedding = np.array(transcript, dtype="int64")
                word_embedding = torch.from_numpy(word_embedding).long()#float()
                tensor_list.append(word_embedding)
            text_features = torch.stack(tensor_list)
            text_features = text_features.to(args.device)
            
            if args.latent == True:
                x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
            else:
                x = torch.randn((n, 3, self.img_size[0], self.img_size[1])).to(args.device)
            
            if noiseInput ==0:
                x = x_t #+ torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)

            text_features = text_features.to(args.device)
            #t = (torch.ones(n) * i).long().to(self.device)

            #predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
            
            for i in reversed(range(1, self.noise_steps)):
                

                with open("./flags/stopFlagCVL.txt","r") as f:
                    flag = int(f.read())
                
                if flag == 0:
                    epoch = args.epochs+1
                    i = 0
                    break                
            
                t = (torch.ones(n) * i).long().to(self.device)
                
                #print("\n\t i:",i," flag =",flag)

                if args.fullSampling or ((i%(100)  ==0 or i==self.noise_steps or i==(self.noise_steps-1) or (epoch>3 and i%(25) ==0) or (epoch>5 and i%(15) ==0) or (epoch>10 and i%(10) ==0) or epoch>50==0)):
                    modelCall+=1
                                        
                    if args.phosc ==1 or args.phos ==1:
                        
                        #print(x.shape)#," phoscLabels.shape:",phoscLabels.shape," text_features.shape:",text_features.shape," \t labels:",labels.shape)
                        
                        
                        #print("\n\t before text_features:",text_features)
                        #print("\n\t text_features:",text_features)
                        
                        
                        
                        # Create a mask where elements are True if they are not equal to 52, and False if they are equal to 52
                        mask = text_features != 52

                        # Count the number of 52 in each row
                        count_52 = (~mask).sum(dim=1)

                        # Expand the mask to have the same shape as text_features
                        mask = mask.unsqueeze(2).repeat(1, 1, 2)

                        # Create a new tensor by combining the original tensor and a tensor of 52s using the mask
                        #text_features = torch.cat([text_features[mask], torch.full_like(text_features, 52)], dim=2)

                        # Adjust the count of 52 to match the original count in each r"""ow
                        
                        """
                        for i in range(result.size(0)):
                            num_to_insert = count_52[i]
                            text_features[i, -num_to_insert:] = 52
                        
                        
                        """
                        # Print the size of 'text_features' before and 'result' after transformation
                        #print("Size Before:", text_features.size())
                        #print("Size After:", result.size())
                        
                        #print("\n\t After text_features:",text_features)
                        
                        
                        #input("check!!!")
                        
                        #print("1.")
                        predicted_noise = model(x, phoscLabels,timesteps=t,context=text_features, y=labels)        
                    else:              
                          
                        #predicted_noise = model(x,None,timesteps=t,context=text_features,y=labels)                    
                        #print("2.")
                        #print("\n\t s_id:",s_id,"\t x.shape:",x.shape," allStyImgAvg.shape:",allStyImgAvg.shape," t.shape:",t.shape," text_features.shape:",text_features.shape)

                        if args.charImages == 0:
                            original_images = None
                            #predicted_noise,attn1,attn2,attn3 = model(x, None, t, text_features, labels)
                            #predicted_noise,attn1,attn2,attn3 = model(x,"no_wrdChrWrStyl",original_images=None,timesteps=t,context=text_features,y=labels)
                            
                            
                            if args.wordEmb:
                                predicted_noise,hReturn = model(x,allStyImgAvg,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)
                            else:
                                new_style_images = None
                                """
                                predicted_noise = model(i,x,allStyImgAvg,
                                                        new_style_images=new_style_images, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)
                                """
                                
                                predicted_noise = model(
                                    i=i, x=x, allStyImgAvg=allStyImgAvg,  # Positional
                                    new_style_images=new_style_images,  # Keyword
                                    original_images=original_images,
                                    timesteps=t,
                                    context=text_features,
                                    y=s_id,
                                    or_images=None
                                )
                                
                                #predicted_noise = model(i,x,allStyImgAvg,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)


                                    
                            #      forward(x,allStyImgAvg,new_style_images=None, original_images=None, timesteps=None, context=None, y=None,epoch = None, original_context=None, or_images=None, mix_rate=None, **kwargs)        
                            #     #def forward(self, x,allStyImgAvg,new_style_images=None, original_images=None, 
    # timesteps=None, context=None, y=None,epoch = None, original_context=None, or_images=None, mix_rate=None, **kwargs):

                else:
                    pass
                #allT.append(predicted_noise)
                
                #all_noises.append(predicted_noise.detach().cpu())  # Append the noise tensor to the list
                
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                    
                if args.fullSampling:
                    x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) #+ torch.sqrt(beta) * noise            
                else:
                    x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) #+ torch.sqrt(beta) * (noise/10)        
                    
                
                #x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise

            #model.train()
            if args.latent==True:
                
                latents = 1 / 0.18215 * x
                
                # Assuming your latent image tensor is 'latents'
                # latents.shape = (BS, 4, 8, 32)

                #latents = eraser(latents)          
                image = vae.decode(latents).sample

                image = (image / 2 + 0.5).clamp(0, 1)
                            
                allT.append(image)
                
                image = image.cpu().permute(0, 2, 3, 1).numpy()
        
                image = torch.from_numpy(image)
                #x = image.permute(0, 3, 1, 2)
                allX.append(image.permute(0, 3, 1, 2))

            else:
                x = (x.clamp(-1, 1) + 1) / 2
                x = (x * 255).type(torch.uint8)

        #print("\n\t modelCall:",modelCall)


        allT = torch.stack(allT)
        allT = allT.squeeze(0)

        if args.attentionMaps ==1:
            return 0,allX,allT,attn1,attn2,attn3,hReturn
        elif args.attentionMaps ==0 and args.wordEmb:
            return 0,allX,allT,0,0,0,hReturn
        else:
            return 0,allX,allT,0,0,0
            

def makeDir(dumpPath):
    if not os.path.isdir(dumpPath):
        os.mkdir(dumpPath)



"""

source /cluster/datastore/aniketag//allEnv/newDiffusion/bin/activate
cd /cluster/datastore/aniketag/newWordStylist/WordStylist/
python3 regenerateFromtrain2.py &>./logs/OovAllWritersTrainSet4.txt

"""



def train(diffusion, model, ema, ema_model, vae, optimizer, mse_loss,num_classes, vocab_size, transforms, args):
    model.eval()
    
    print('Data generation started....')
    
    tick = time.time()

    allAcceptedImages = dict()
    
    #writerCharDictPath = "/cluster/datastore/aniketag/allData/wordStylist/writer_char_images.pkl"

    """
    if os.path.isfile(writerCharDictPath):
        with open(writerCharDictPath,"rb") as f:
            writer_char_images = pickle.load(f)        
    """

    midFeatures = dict()
    
    from utils.dumpImages import dump_images


    for epoch in range(args.epochs):
        
        print('\n\t Epoch:', epoch)
        writerDumpPath = dumpPath#+"//"+str(epoch)+"//"/cluster/datastore/aniketag/allData/syntheticData/train/icpr/wordStylistAuthorModel1
        if not os.path.isdir(writerDumpPath):
            os.mkdir(writerDumpPath)                                                            
            
            print("\n\t writerDumpPath:",writerDumpPath)
        
        with open("./flags/stopFlagCVL.txt","r") as f:
            flag = int(f.read())
        
        
        if flag == 0:
            epoch = args.epochs+1
            break

        """
            add images to dataloader except epoch 0
        """

        if 0:#epoch ==-1:
            
            print("\n\t initial length:",len(loader)*args.batch_size)
            pbar = tqdm(loader)
        
        else:
            
            """
                create new dataloader
            """
            train_loader,style_classes,wr_dict,full_dict,image_wr_dict,img_word_dict= createDataLoader(args,transforms)
            
            print("\n\t train_loader len:",len(train_loader),flush=True)
            pbar = train_loader #tqdm(train_loader)
        
        
        #for i, (image,charJoinImg,image_name,word, s_id, wordLabel,phoscLabels,writer_char_images) in enumerate(pbar):
            
        #for i, (image_name,textWord,word, s_id,s_id2,style_paths,allStyleImages,allStyImgAvg) in enumerate(pbar): #,allStyleImages

        try:
        
            for i, (image_name,images,textWord, word, s_id,style_paths,allStyleImages,allStyImgAvg) in enumerate(pbar): #,allStyleImages

                try:
                
                    #print("\n\t image_name:",image_name," s_id:",s_id)

                    #print("\n\t image_name:",image_name," s_id2:",s_id2)

                    
                    #print("\n\t word:",textWord," s_id:",s_id)
                    #print("\n\t epoch:",epoch," \t i:",i,"\t image_name:",image_name,"\t word:",wordLabel," \t s_id:",s_id)#,"\t phoscLabels:",phoscLabels)

                    #print("\n\t image.shape:",image.shape) #,"\t tempImg.shape:",charJoinImg.shape)
                    
                    #dump_images(image, "./imageDump")
                            
                    with open("./flags/stopFlagCVL.txt","r") as f:
                        flag = int(f.read())
                    
                    
                    if flag == 0:
                        epoch = args.epochs+1
                        break
                    
                    #print("\n\t i:",i," flag =",flag," no of keys:",len(writer_char_images.keys()))

                    text_features = word.to(args.device)
                    s_id = s_id.to(args.device)
                    allStyImgAvg = allStyImgAvg.to(args.device)
                    #s_id1 = s_id+epoch
                    #s_id1[s_id1 > 339] = s_id[s_id1 > 339]  


                    if args.sidChange == 1:# and epoch >1:
                        
                        
                        if args.lang == "ENG":
                            if random.random()<0.5:
                                s_id1 = s_id+random.randint(1,170)
                                s_id1[s_id1>338] = s_id[s_id1>338]

                            else:                
                                s_id1 = s_id-random.randint(1,170)
                                s_id1[s_id1<0] = s_id[s_id1<0]
                                
                        else:
                            
                            if random.random()<0.5:
                                s_id1 = s_id+random.randint(1,23)
                                s_id1[s_id1>48] = s_id[s_id1>48]

                            else:                
                                s_id1 = s_id-random.randint(1,23)
                                s_id1[s_id1<0] = s_id[s_id1<0]                    
                            
                            #print("\n\t sid1:",s_id1)
                            
                    else:
                        s_id1 = s_id #* 0 + epoch +220
                    
                    #continue 
                    try:
                        s_id = s_id1.to(args.device)
                    except Exception as e:
                        pass
                    
                    
                    # /cluster/datastore/aniketag/newWordStylist/WordStylist/delMe1.txt
                    t = diffusion.sample_timesteps(s_id.shape[0]).to(args.device)
                    #print("\n\t t:",t )
                    
                    #print("\n\t t.shape:",t.shape,"\t x_t.shape:",x_t.shape,"\tnoise.shape:",noise.shape)
                    
                    
                    if np.random.random() < 0:
                        labels = None
                    
                    #predicted_noise = model(_, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)
                                
            
                    if args.ocr ==1:# and random.random()< 0.1 and args.partialCTC: 

                            
                        #print("\n\t calculating and using CTC loss")
                        #dumpPath = args.save_path+str(epoch) #+'//images//'
                        #delAll(dumpPath) # clears previous images
                        """
                        if args.savedOcrImages:
                            print("\n\t making:",dumpPath)
                            makeDir(dumpPath)
                        """
                        #dumpPath = args.save_path+'//images//'+str(epoch)+"//"
                        
                        #print("\n\t dumpPath:",dumpPath)
                        """
                        if args.savedOcrImages:
                            makeDir(dumpPath)
                                        
                        """
                        noiseInput = 1 
                        emaOld = 0
                        x_t = None
                        #ema_sampled_images,allImages,allTensors = diffusion.sampling3(x_t,wordLabel, ema_model,ema_model1, vae,emaOld,noiseInput, n=len(s_id), x_text=wordLabel, labels=s_id, args=args)
                        
                        if args.wordEmb:
                            ema_sampled_images,allImages,allTensors,attn1,attn2,attn3,hReturn = diffusion.sampling3(epoch,x_t,textWord,s_id,allStyImgAvg, ema_model, vae,emaOld,noiseInput, n=len(s_id), x_text=text_features, labels=s_id, args=args)

                        else:
                            ema_sampled_images,allImages,allTensors,attn1,attn2,attn3 = diffusion.sampling3(epoch,x_t,textWord,s_id,allStyImgAvg, ema_model, vae,emaOld,noiseInput, n=len(s_id), x_text=text_features, labels=s_id, args=args)

                        
                        if args.savedOcrImages:
                            
                            
                            #dumpPath = args.save_path+str(epoch)+"//" #+ wordLabel[tempIndx]
                            #dumpPath = args.save_path+str(0)+"//" 
                            #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/norwegian/batch2/"#savePath1+str(0)+"//"
                            
                            if not os.path.isdir(dumpPath):
                                os.mkdir(dumpPath)                                                    
                            
                            print("\n\t writing images at location:",writerDumpPath)
                            for imageNo,ema_sampled_images1 in enumerate(allImages):# allImages[-1:]
                                
                                """
                                    take images into batch one by one
                                """
                                
                                gt = []
                                #sampled_ema_image = []
                                for tempIndx,tempImage in enumerate(ema_sampled_images1):
                                    
                                    #writeImgName = f"{image_name[tempIndx]}_{wordLabel[tempIndx]}_{i}__{epoch}_{str(imageNo)}_{t[tempIndx]}.png" # last 0 is for non random noise based generation, noise is image generated from forward process

                                    #writerID = str(s_id2[tempIndx].item())
                                    txt = textWord[tempIndx]
                                    imgNameWrite = image_name[tempIndx] 
                                    imgNameWrite = imgNameWrite.split(".png")[0]
                                    imgNameWrite = imgNameWrite#+"_"+writerID #+"_add_"
                                    
                                    writeImgName = f"{imgNameWrite}_{txt}.png" # last 0 is for non random noise based generation, noise is image generated from forward process

                                    
                                    #print("\n\t writeImgName:",writeImgName," .shape",tempImage.shape," tempIndx:",tempIndx," writing:",os.path.join(dumpPath, writeImgName))
                                    gt.append([dumpPath+writeImgName,textWord[tempIndx]])
                                    
                                    sampled_ema_image = save_images(writerDumpPath,tempImage, os.path.join(writerDumpPath, writeImgName), args)
                                    
                                    try:
                                    
                                        midFeatures[writeImgName] = hReturn[tempIndx]
                                        print("\n\t tot keys:",len(midFeatures.keys())," writeImgName:",writeImgName)
                                    
                                    except Exception as e:
                                        pass
                                        
                                    
                                    #sampled_ema_image = save_images(writerDumpPath,hReturn, os.path.join(writerDumpPath, writeImgName), args)

                                    if args.attentionMaps == 1:
                                        sampled_ema = save_Attention(writeImgName,txt,tempIndx,sampled_ema_image,attn1,attn2,attn3,writerDumpPath,tempImage, os.path.join(writerDumpPath, writeImgName), args)
                                    
                                    """
                                    print("\n\t dumping .pkl file:")
                                    
                                    savePath = "/cluster/datastore/aniketag/allData/syntheticData/train/midFeatures.pkl"
                                    with open(savePath, 'wb') as f:
                                        pickle.dump(midFeatures, f)
                                        print(f"writerStyleDict successfully saved to {savePath}")
        
                                    """
                                    
                        continue
                        #myDataset = IAMDataset1
                        args.dataset_folder = dumpPath #os.path.join(wordStylistBase,"wordStyleOutPut_1000_preprocess_0_mini","images","20//")
                        
                        allTensors = torchProcess(allTensors)
                        ctc_loss = lambda y, t, ly, lt: nn.CTCLoss(reduction='sum', zero_infinity=True)(F.log_softmax(y, dim=2), t, ly, lt) / allTensors.shape[0] #args.batch_size
                        
                        #dumpImages(allTensors,"./savedTensors/",str(1))
                        #print("\n\t 1.allTensors:",allTensors[0].min().item()," \t max:",allTensors[0].max().item())

                        fheight, fwidth = fixed_size[0], fixed_size[1]
                        
                        allTensors = tensor_centered(allTensors, (fheight, fwidth), centering=(.5, .5), border_value=0.0)

                        #allTensors = allTensors.cpu().numpy()
                        #allTensors = (allTensors * 255).astype(np.uint8) #[0]

                        #dumpImages(allTensors,"./savedTensors/",str(1))

                    
                        output1,dec_transcr1 = callOCR(net,allTensors)
                        
                        output1.requires_grad = False
                        
                        #print("\n\t dec_transcr:",dec_transcr)
                        
                        """
                        for w,d,d1 in zip(wordLabel,output1,dec_transcr1):
                            #print("\n\t original:",w,"\t d1:",d1," \t match:",d==d1)
                            print('orig:' + w,"\t d1:",d1, file=sys.stderr)
                        """


                        correctCount = 0
                        totCount = 0
                        delCount = 0
                        
                        delImageName = []
                        
                        #image_names.append(currImgName[0])
                        
                        """
                            1. copy generated images
                            2. Delete ocr failed images
                        """       
                    # print("\n\t copying and deleting images!!!")

                        #copyTo = gt[totCount][0].split("0//")[1]

                        
                        #print("\n\t copying correct image to location:",dumpBasePath+split+batchFolder)
                        
                        if i %1 ==0:
                            for w,d1 in zip(wordLabel,dec_transcr1):
                                

                                if w==d1:
                                    #print("\n\t gt value:",gt[totCount][0])
                                    correctCount+=1
                                    
                                    #copyTo = gt[totCount][0].split("dataGenPipeline/0//")[1]
                                    
                                    copyTo =  os.path.basename(gt[totCount][0])
                                    writeImgName = copyTo
                                    allAcceptedImages[copyTo] = 1

                                    tempImage = ema_sampled_images1[totCount]
                                    sampled_ema = save_images(writerDumpPath,tempImage, os.path.join(writerDumpPath, writeImgName), args)

                                    #os.copy(gt[totCount][0],"./dataGenPipeline/accepted/"+copyTo)
                                    #shutil.copy("","") # "./dataGenPipeline/accepted/"
                                    
                                else:
                                    delCount+=1
                                """
                                else:
                                    
                                    writeImgName = f"{image_name[tempIndx]}_{wordLabel[tempIndx]}.png"
                                    delImageName.append(gt[totCount][0])
                                    os.remove(gt[totCount][0])
                                    delCount+=1
                                """
                                totCount+=1
                            #os.remove(savePath1)

                            #shutil.rmtree(savePath1+"//0//")
                            #os.makedirs(savePath1+"//0//",exist_ok=True)
                            
                        print("\n\t correctCount:",correctCount," \t totCount:",totCount,"\t accuracy:",(correctCount*1.0/totCount),"\t tot accepted:",len(os.listdir(writerDumpPath)),
                                " \t delCount:",delCount," tot images:",len(os.listdir(writerDumpPath)))
                
                except Exception as e:
                    print("\n\t exception:",e)
                    pass    
                #exit()   
                #input("check!!!")
                # Create a dictionary to store layer-wise weight averages
                weight_averages = {}
        
                
                #print("\n\t time taken by batch:",epoch,"\t : ",print_time(time.time()-tick)," \t batch number:",i," correctCount:",correctCount)   
                
            
        except Exception as e:
            print("\n\t exception:",e)
        print("\n\t time taken by epoch:",epoch,"\t : ",print_time(time.time()-tick))   
        


import warnings
warnings.filterwarnings("ignore")

#from htr.utils import word_dataset,iam_dataset
#from htr.utils.iam_dataset import *
#from htr.utils import config
from htr.models import HTRNet
from htr.utils.config import head_type,cnn_cfg,head_cfg,flattening,stn,fixed_size

#from htr.htrInference import *
#from  ResPhoSCNetZSL.modules.datasets import phosc_dataset
import pickle

"""
    check authorBasePath,phosc,phosc,allInOneIndx (No of characters)
    gtPath,savePath, sidChange,fullSampling,trascriptionPlusOCR
"""
def main():
    '''Main function'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4) 
    parser.add_argument('--img_size', type=int, default=(64, 256))  
    parser.add_argument('--dataset', type=str, default='iam', help='iam or other dataset') 
    
    #UNET parameters
    parser.add_argument('--channels', type=int, default=4, help='if latent is True channels should be 4, else 3')  
    parser.add_argument('--emb_dim', type=int, default=320)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_res_blocks', type=int, default=4)
    #parser.add_argument('--save_path', type=str, default='./save_path/')
    parser.add_argument('--device', type=str, default="cuda:0") 
    parser.add_argument('--wandb_log', type=bool, default=False)
    parser.add_argument('--latent', type=bool, default=True)
    parser.add_argument('--img_feat', type=bool, default=True)
    parser.add_argument('--interpolation', type=bool, default=False)
    parser.add_argument('--writer_dict', type=str, default='./writers_dict.json') #
    parser.add_argument('--stable_dif_path', type=str, default="/cluster/datastore/aniketag/allData/supportingSoftwares/stableDiffusion/", help='path to stable diffusion')
    parser.add_argument('--iam_path', type=str, default="", help='path to iam dataset (images 64x256)')

    # experiment wise changing parameter
    gt_train = "/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/gan.iam.tr_va.gt.filter27"
    parser.add_argument('--gt_train', type=str, default= gt_train) #  

    
    parser.add_argument('--csvRead', type=str, 
                        default="", 
                        help='training info from .csv instead of authors file') 
    
    parser.add_argument('--loadPrev', type=int, default=1,help ="model from authorBasePath gets loaded")

    
    parser.add_argument('--save_path', type=str, default=save_path,help = "this is location where it savesthe new model" ) 
    #parser.add_argument('--saveModelName', type=str, default= saveModelName ,help = "by this name save model at save_path" ) 
    parser.add_argument('--saveModelName', type=str, default= saveModelName,help = "by this name save model at save_path" ) 

    #ema_ema_charImageNoWriter_2_qkvChange.pt
    
    parser.add_argument('--trascriptionPlusOCR', type=int, default=0,help = "it joins transcription and OCR prediction as a conditional input")

    parser.add_argument('--phosc', type=int, default=0)
    parser.add_argument('--phos', type=int, default=0)
    parser.add_argument('--authorBasePath', type=str, default= authorBasePath,help = "This is old model path") # './wordStyleOutPut_600_preprocess_0/'
    #parser.add_argument('--lang', type=str, default= ["eng","nor"][0],help = "language") 

    parser.add_argument('--stopFlag', type=str, default = "./flags/stopFlagCVL.txt",help ="flag to stop program") # partialLoad
    parser.add_argument('--partialLoad',  type=int, default=0)

    parser.add_argument('--imgConditioned', type=int, default=0,help = "entire original image passed through preprocessing part and those embedding added with text embeddings")
    parser.add_argument('--vaeFromDict', type=int, default=1)
    parser.add_argument('--wrdChrWrStyl', type=int, default=0)
    parser.add_argument('--charImages', type=int, default=0)
    parser.add_argument('--augMaps', type=int, default=0,help = "This augments the feature map ath the training time")
    parser.add_argument('--attentionMaps', type=int, default=0,help= "return attention maps")
    parser.add_argument('--attentionVisualition', type=int, default=0,help= "visualise attention maps")
    #parser.add_argument('--noWriter', type=int, default=0,help= "visualise attention maps")
    parser.add_argument('--ocrTraining', type=int, default=0) 
    parser.add_argument('--erase', type=int, default=0,help = "draw verticle lines which erases input image ") 
    parser.add_argument('--charLevelEmb', type=int, default=0,help = "the word level embeddings are calculated by concatenating char level embeddings")
    parser.add_argument('--transformer', type=int, default=0, help='uses transformer to extract style')
    parser.add_argument('--multiHeadAttention', type=int, default=0, help='uses multiHeadAttention to extract style') 
    parser.add_argument('--sameStyleCrop', type=int, default=0, help='uses same image crop fraom writer as a style instead of random crop')
    parser.add_argument('--addEmb', type=int, default=0, help='add context and stylre embedding')
    parser.add_argument('--diffPen', type=int, default=1, help='add context and stylre embedding')
    parser.add_argument('--lang', type=str, default= lang,help = "language") 
    parser.add_argument('--sidChange', type=int, default=0,help = "this modifies the writer while generating data")
    parser.add_argument('--ocr', type=int, default=1, help='perform OCR of the image!!!')   # savedOcrImages
    parser.add_argument('--fullSampling', type=int, default=1, help='call model every time')
    parser.add_argument('--savedOcrImages',  type=int, default=1)
    parser.add_argument('--contextStyler', type=int, default=0, help='apply cross Attention on context embeddings')
    parser.add_argument('--wordEmb', type=int, default=0, help='for word spotting') # 
    parser.add_argument('--vaeFromDictPath', type=str, default= vaeFromDictPath,help = "vaeFromDictPath")

    parser.add_argument('--batchCrossAttention', type=int, default=0, help='inject another image feature this # indicates self srength') # 
    parser.add_argument('--spatialCross', type=int, default=0, help='spatialLayoutChange') # 
    parser.add_argument('--globalStylePath', type=str, default=globalStylePath)

    args = parser.parse_args()
    
    print("\n Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")    

    print("\n")

    
    assert args.phosc != 1 or MAX_CHARS == 10, "MAX_CHARS should be 10 when args.phosc is 1"
    assert args.phos != 1 or MAX_CHARS == 10, "MAX_CHARS should be 10 when args.phos is 1"

    assert not (args.phosc == 1 and args.trascriptionPlusOCR == 1), "both can not be 1 at same time"
    assert not (args.phosc == 1 and args.phos == 1), "both can not be 1 at same time"

    assert args.trascriptionPlusOCR != 1 or MAX_CHARS == 42, "MAX_CHARS should be 42 when args.trascriptionPlusOCR is 1"
    assert args.trascriptionPlusOCR != 1 or MAX_CHARS == 42, "MAX_CHARS should be 42 when args.trascriptionPlusOCR is 1"

    assert not (args.phosc == 1 and args.trascriptionPlusOCR == 1), "both can not be 1 at same time"
    assert not (args.phos == 1 and args.trascriptionPlusOCR == 1), "both can not be 1 at same time"



    if args.wandb_log==True:
        runs = wandb.init(project='DIFFUSION_IAM', name=f'{args.save_path}', config=args)

        wandb.config.update(args)
    
    #create save directories
    setup_logging(args)

    print('character vocabulary size', vocab_size)
    
    if args.dataset == 'iam':
        """
        class_dict = {}
        for i, j in enumerate(os.listdir(f'{args.iam_path}')):
            class_dict[j] = i
        """
        transforms = torchvision.transforms.Compose([
                        torchvision.transforms.ToTensor(),
                        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                            ])
        logger.info("\n\t opening file:%s",args.gt_train)
        
        allowed = dict()        
        with open("./logs/allLogsICDAR/cvl_keys_output.txt", 'r') as f:
            allowed_train_data = f.readlines()

        # Populate the dictionary
        for line in allowed_train_data:
            key = line.strip()+".tif"  # Remove any leading/trailing whitespace, including newline
            allowed[key] = None  # Assign a default value (e.g., None) for each key

        # Print the number of keys and a few of them to verify
        print("\n\t Number of keys in allowed dictionary:", len(allowed))        
    
            
        with open(args.gt_train, 'r') as f:
            train_data = f.readlines()
            train_data = [i.strip().split(' ') for i in train_data]
            
            if args.partialLoad:
                train_data_len = int(len(train_data)*args.partialLoad)
                train_data = train_data[:train_data_len]
                
                print("\n\t train_data_len =",len(train_data))

            wr_dict = {}
            full_dict = {}
            image_wr_dict = {}
            img_word_dict = {}
            writerImageDict = {}
            wr_index = 0
            idx = 0
            maxWordLen = 0
            
            

            for indx,i in enumerate(train_data):
                
                #print("\n\t i:",i)
                
                s_id = i[0].split(',')[0]
                #image = i[0].split(',')[1] + '.png'
                
                if args.lang == "GerEng":
                    image = i[0].split(',')[1] + '.tif'
                else:
                    image = i[0].split(',')[1]+ '.png'
                #print("\n\t 1.i:",i)

                if not image in allowed:
                    continue
                
                transcription = i[1]
                #    'äöüæøïåòóÆØ'
                if "ä" in transcription or "ö" in transcription or "ü" in transcription or "æ" in transcription or "ø" in transcription or "ï" in transcription or "å" in transcription or "ò" in transcription or "ó" in transcription or "Æ" in transcription or "Ø" in transcription:    
                    continue
                
                #print(s_id)
                full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
                image_wr_dict[image] = s_id
                img_word_dict[image] = transcription
                idx += 1
                if s_id not in wr_dict.keys():
                    wr_dict[s_id] = wr_index
                    wr_index += 1
                    
                maxWordLen = max(maxWordLen,len(transcription))
                
                if s_id in writerImageDict:
                    writerImageDict[s_id].append(image)
                else:
                    writerImageDict[s_id] = list()
                    writerImageDict[s_id].append(image)
            
            """
            logger.info("maxWordLen:%s total record:%s",maxWordLen,i)
            print('number of train writer styles', len(wr_dict))
            """
            style_classes=283 #len(wr_dict)
            logger.info("maxWordLen:%s total record:%s writerImageDict:%d",maxWordLen,idx,len(writerImageDict.keys()))
            
            print("\n\t maxWordLen:",maxWordLen,"\t total record:",idx," len(writerImageDict.keys()):",len(writerImageDict.keys()))
            
            print('\n\t number of train writer styles:', len(wr_dict)," style_classes=",style_classes)
            
            #style_classes=339#len(wr_dict)
        
        # create json object from dictionary if you want to save writer ids
        json_dict = json.dumps(wr_dict)
        f = open("writers_dict_train.json","w")
        f.write(json_dict)
        f.close()
        
        #print("\n\t writerImageDict:",writerImageDict)
        
        """
        if args.vaeFromDict==1:
            styleDictCreation = IAMDataset(full_dict, args.iam_path,writerImageDict, wr_dict, args, transforms=transforms)

            styleDictCreation.createStyleDict()

            del styleDictCreation
        """
        
        if 0:
            train_ds = IAMDataset(full_dict, args.iam_path,writerImageDict,wr_dict,image_wr_dict, args)
        
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    
    #unet = UNetModel(image_size = args.img_size, in_channels=args.channels, model_channels=args.emb_dim, out_channels=args.channels, num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes, context_dim=args.emb_dim, vocab_size=vocab_size, args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device)    

        
    if args.phosc == 1 or args.phos == 1:
        #print("\n\t phosc")
        unet = UNetModelPhosc(image_size = args.img_size, in_channels=args.channels,
                        model_channels=args.emb_dim, out_channels=args.channels,
                        num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                        channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes,
                        context_dim=args.emb_dim, vocab_size=vocab_size, 
                        args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device) 
        
        
    else:
        print("\n\t original style_classes:",style_classes)
        
        unet = UNetModel(args,image_size = args.img_size, in_channels=args.channels, model_channels=args.emb_dim, out_channels=args.channels, num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                         channel_mult=(1, 1), num_heads=args.num_heads, 
                         num_classes=283, context_dim=args.emb_dim, vocab_size=vocab_size,max_seq_len=OUTPUT_MAX_LEN).to(args.device)    

    print("\n\t trying to load models!!!")

    # /cluster/datastore/aniketag/allData/wordStylist/models/IAM/styCrossAttention/models
    #modelPath = "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/styCrossAttention/models/ckpt.pt"

    #modelPath = args.authorBasePath+"/ckpt.pt"#"/cluster/datastore/aniketag/allData/wordStylist/models/IAM/styCrossAttentionTrain10Head/models/ckpt.pt"
    
    #modelPath= "/cluster/datastore/aniketag/allData/wordStylist/models/IAM/styCrossAttentionTrain10Head/models/ema_ckpt.pt"
    
    modelPath= "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/CVL/models/ckpt.pt"
    
    if args.loadPrev == 1:# and os.path.isfile(args.save_path+saveModelName):
        
        unet.load_state_dict(torch.load(modelPath),strict=False) # change

        #unet.load_state_dict(torch.load(modelPath,map_location=args.device),strict=False) # change
        #unet.load_state_dict(torch.load(args.save_path+saveModelName,map_location=args.device),strict=False)
        print("\n\t unet model loaded from:",modelPath)

    unet = unet.to(args.device)
    
    optimizer = optim.AdamW(unet.parameters(), lr=0.0001)
    
    mse_loss = nn.MSELoss()
    diffusion = Diffusion(img_size=args.img_size, args=args)
    
    ema = EMA(0.995)
    ema_model = copy.deepcopy(unet).eval().requires_grad_(False)

    #ema_model.load_state_dict(torch.load(modelPath,map_location=args.device),strict=False)
    
    #ema_model = ema_model.to(args.device)
    
    
    #modelPath = args.authorBasePath+"/ema_ckpt.pt"
    
    if args.loadPrev == 1 and os.path.isfile(modelPath):
        ema_model.load_state_dict(torch.load(modelPath),strict=False)# change
        print("\n\t ema model loaded from ",modelPath)
    
    if args.latent==True:
        print('Latent is true - Working on latent space')
        vae = AutoencoderKL.from_pretrained(args.stable_dif_path, subfolder="vae")
        vae = vae.to(args.device)
        
        # Freeze vae and text_encoder
        vae.requires_grad_(False)
    else:
        print('Latent is false - Working on pixel space')
        vae = None

    
    train(diffusion, unet, ema, ema_model, vae, optimizer, mse_loss, style_classes, vocab_size, transforms, args)

if __name__ == "__main__":
    main()
  
  
