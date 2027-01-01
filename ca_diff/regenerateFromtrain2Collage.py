# python3 regenerateFromtrain2Collage.py &>./allLogs/delMe2.txt

import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image,ImageOps,ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset
import torchvision
from tqdm import tqdm
from torch import optim
import copy
import argparse
import json
from diffusers import AutoencoderKL
from copy import deepcopy

from unet3 import UNetModel as UNetModelAttention
#from unet_Attention import UNetModel as UNetModelAttention

#from unetOriginalAttention2 import UNetModel as UNetModelAttention

#from unetOriginal import UNetModel

print("\n\t importing fraom unet!!!")
from unet4 import UNetModel

from unetPhosc import UNetModelPhosc
from  ResPhoSCNetZSL.modules.datasets import phosc_dataset


import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from utils.tensorProcess import *
import random 
import pandas as pd
import shutil
from utils.dataGenerationConfigICPR import *
from boxAttention import * 
#from utils.dataGenerationConfig import *
import matplotlib.pyplot as plt

import random

import logging
import os
from copy import deepcopy

import torchvision.transforms as transforms
from PIL import Image
from saveOutput import *

logging.basicConfig(
    format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('//cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/logs/delMe2.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)
logger = logging.getLogger('wordStylistGenerationLogs')
logger.info('--- wordStylistGenerationLogs ---')


# 
#os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
os.environ['PYTHONUNBUFFERED'] = '1'


"""
    styleClasses in createDataLoader 
    check authorBasePath,phosc,phosc,allInOneIndx (No of characters)
    gtPath,savePath, sidChange,fullSampling
"""




MAX_CHARS = 10
OUTPUT_MAX_LEN = MAX_CHARS #+ 2  # <GO>+groundtruth+<END>

#c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'

if lang == "ENG":
    #c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'
    c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' # icpr
    
    #c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'
    
    """
    c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'

    classes = ' _ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    """
    ocr_classes = ' _ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    #classes = ' _ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'

elif lang == "NOR":
    c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅabcdefghijklmnopqrstuvwxyzæøå'
    classes = '_' + ''.join(c_classes)


cdict = {c:i for i,c in enumerate(c_classes)}
icdict = {i:c for i,c in enumerate(c_classes)}

cdict_ocr = {c:i for i,c in enumerate(ocr_classes)}
icdict_ocr = {i:c for i,c in enumerate(ocr_classes)}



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
    new_label_len = []
    ll = [letter2index[i] for i in labels]
    new_label_len.append(len(ll) + 2)
    ll = np.array(ll) + num_tokens
    ll = list(ll)
    #ll = [tokens["GO_TOKEN"]] + ll + [tokens["END_TOKEN"]]
    num = OUTPUT_MAX_LEN - len(ll)
    if not num == 0:
        ll.extend([tokens["PAD_TOKEN"]] * num)  # replace PAD_TOKEN
        #ll = [tokens["PAD_TOKEN"]] * num + ll  # Pre-padding

        
    return ll


def label_padding1(labels, num_tokens):
    new_label_len = []
    ll = [letter2index[i] for i in labels]  # Convert labels to indices
    new_label_len.append(len(ll) + 2)  # Include length for start/end tokens
    ll = np.array(ll) + num_tokens
    ll = list(ll)

    # Calculate how much padding is needed
    total_padding = OUTPUT_MAX_LEN - len(ll)
    
    # Calculate padding before and after the text
    pad_before = total_padding // 2
    pad_after = total_padding - pad_before

    # Add padding tokens before and after the text
    ll = [tokens["PAD_TOKEN"]] * pad_before + ll + [tokens["PAD_TOKEN"]] * pad_after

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
tok = False
if not tok:
    tokens = {"PAD_TOKEN": 52}
else:
    tokens = {"GO_TOKEN": 52, "END_TOKEN": 53, "PAD_TOKEN": 54}
num_tokens = len(tokens.keys())
print('num_tokens:', num_tokens)


print('num of character classes', char_classes)
vocab_size = char_classes + num_tokens

# save_images  (writerDumpPath,orgImg,imageNo, os.path.join(writerDumpPath, writeImgName),args, writeImgName)
def save_images(dumpPath,images, path, args, writeImgName):#,**kwargs):
    
    """
    if args.dumpOrg ==1:
        orgImgs.save("/cluster/datastore/aniketag/allData/syntheticData/train/delMe/original/"+writeImgName)
    """ 
    grid = torchvision.utils.make_grid(images, **kwargs)
    if args.latent == True:
        im = torchvision.transforms.ToPILImage()(grid)
    else:
        ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
        im = Image.fromarray(ndarr)
        
    print("\n\t saving at:",path)
    im.save(path)
    return im


def save_Attention(writeImgName,txt, tempIndx, currImg, attn1, attn2, attn3, dumpPath, images, path, args):

    # /cluster/datastore/aniketag/allData/syntheticData/train/delMe/maps
    mapPath = "/cluster/datastore/aniketag/allData/syntheticData/train/delMe/maps/maps3/"

    #print("\n\t attention visualization attn3.shape:", attn3.shape, " sampled_ema_image.shape:", currImg.size)
    #logger.info("\n\t attention visualization attn3.shape: %s sampled_ema_image.shape: %s", attn3.shape, currImg.size)
    try:
        print("\n\t attention visualization attn2.shape:", attn2.shape, " len(attn2):", len(attn2))

    except Exception as e:
        pass
    
    BS = attn3.shape[0]
    noChars = attn3.shape[-1]

    #print("\n\t txt:",txt," ",len(txt))
    
    """
        for all characters
    """

    for charIndx in range(noChars):

        """
            for each image in batch
        """
        
        if charIndx>7:#charIndx>0:#len(txt):
            break

        # Save attention map for all three attention layers
        #for attn_idx, currAttn in enumerate([attn1, attn2, attn3]):
        
        for attn_idx, currAttn in enumerate([attn2]):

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
            
            # Draw vertical lines after each 10 units
            height, width = currAttnImg.shape
            xindx = 0
            for  x in range(10, width, 10):
                ax.axvline(x=x, color='white', linestyle='--', linewidth=1)            
                ax.text(x, height, f"{xindx}", color='white', fontsize=8, ha='center', va='top', backgroundcolor='black')
                xindx+=1
            try:
                ax.set_title(f"Attention Map for Character {txt[charIndx]} (Layer {attn_idx + 1})")
            except Exception as e:
                ax.set_title(f"Attention Map for Character {charIndx} (Layer {attn_idx + 1})")

                pass
            ax.axis('off')

            # Save the attention map visualization
            try:
                logger.info("\n\t 1.saving map:%s",mapPath)
                plt.savefig(f"{mapPath}/{writeImgName}_{txt}_{charIndx}_{txt[charIndx]}_layer_boxLoss_{attn_idx + 1}.png")
            except Exception as e:
                logger.info("\n\t 2.saving map:%s",mapPath)
                plt.savefig(f"{mapPath}/{writeImgName}_{txt}_{charIndx}_{txt}_layer_boxLoss_{attn_idx + 1}.png")

            plt.close()
            """
            if len(txt)+1 == charIndx:
                break
            """


def save_imagesOrg(orgImgs, writeImgName, args):
    # Ensure the images are moved to CPU and detached
    orgImgs = orgImgs.cpu().detach()

    # Check if the orgImgs is a batch of images
    if len(orgImgs.shape) == 4:  # (batch_size, channels, height, width)
        # Loop through each image in the batch
        for idx, img in enumerate(orgImgs):
            img = transforms.ToPILImage()(img)
            img.save(f"/cluster/datastore/aniketag/allData/syntheticData/train/delMe/original/{writeImgName}_{idx}.png")
    else:
        # Single image case
        img = transforms.ToPILImage()(orgImgs)
        img.save(f"/cluster/datastore/aniketag/allData/syntheticData/train/delMe/original/{writeImgName}.png")

        

def createDataLoader(args,transforms):
    
    allowedCrops = dict()
    
    print("\n\t scanning folder for images:",dumpBasePath+split+batchFolder)
    
    
    os.makedirs(dumpBasePath+split+batchFolder,exist_ok=True) 
     
    if 1:#os.path.isdir(dumpBasePath+split+batchFolder):
        # "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet5/"
        #genAcceptImageList = os.listdir("//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/") #os.listdir(dumpBasePath+split+batchFolder)
        # //cluster/datastore/aniketag/allData/syntheticData/train/icpr//icprRebuital/
        #genAcceptImageList = os.listdir("//cluster/datastore/aniketag/allData/syntheticData/train/icpr//randomExp//") #os.listdir(dumpBasePath+split+batchFolder)

        #genAcceptImageList = os.listdir("///cluster/datastore/aniketag/allData/syntheticData/train/icpr//icprRebuitalWordStylist1//") #os.listdir(dumpBasePath+split+batchFolder)

        genAcceptImageList = os.listdir("///cluster/datastore/aniketag/allData/syntheticData/train///delMe//") #os.listdir(dumpBasePath+split+batchFolder)
        
        for nmImage in genAcceptImageList:
            
            nmImage = nmImage.split(".png")[0]#+'jpg'#+'.png'
            
            nmImage = nmImage.split("_")[:3]
            nmImage = "_".join(nmImage)
            
            #nmImage = nmImage.join(nmImage.split('_')[:-2])
            
            
            #print("\n\t nmImage =",nmImage)
            
            allowedCrops[nmImage] = 1 
            #exit()
        
    print("\n\t No of images already generated :",len(allowedCrops))
    #print("\n\t No of images already generated :",list(allowedCrops)[:5])


    with open(args.gtPath, 'r') as f:
        train_data = f.readlines()
        train_data = [i.strip().split(' ') for i in train_data]
        wr_dict = {}
        full_dict = {}
        image_wr_dict = {}
        img_word_dict = {}
        wr_index = 0
        idx = 0

        if args.partialLoad:
            breakIndex = int(len(train_data) * args.partialLoad)
            
            print("\n\t breakIndex:",breakIndex)
            
        skippedImages = 0
        
        for indx,i in enumerate(train_data):
            
            if args.partialLoad:
                if indx == breakIndex:
                     
                    break
                
            s_id = i[0].split(',')[0]
            image = i[0].split(',')[1] #+ '.jpg'
            
            """
            if indx<5:
                print("\n\t image =",image)
            """
            #print("\n\t 1.:"," len:",len(allowedCrops.keys()))
            
            if  image in allowedCrops.keys() and len(allowedCrops.keys()):
                skippedImages = skippedImages+1
                continue
            
            transcription = i[1]
            
            #print("\n\t transcription =",transcription," i:",i)
            """
                        
            if len(transcription) <=9:
                transcription =transcription + "z"
                 
            transcription = list(transcription)
            transcription[0] = "c"
            transcription[-1] = "m"

            transcription = "".join(transcription)
            """

            #print(s_id)
            full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
            image_wr_dict[image] = s_id
            img_word_dict[image] = transcription
            idx += 1
            if s_id not in wr_dict.keys():
                wr_dict[s_id] = wr_index
                wr_index += 1
            
            
        #print('number of train writer styles', len(wr_dict)," \t indx:",indx)
        
        if args.lang == "ENG":
            #style_classes= 330 #339#len(wr_dict)
            style_classes= 339 #339#len(wr_dict)

        else:
            style_classes= 48
    #print("\n\t i:",i," length:",len(wr_dict)," \t indx:",indx," \t leN:",len(full_dict))
    # create json object from dictionary if you want to save writer ids
    
    json_dict = json.dumps(wr_dict)
    f = open("writers_dict_train.json","w")
    f.write(json_dict)
    f.close()
    
    train_ds = IAMDataset(full_dict, args.iam_path, wr_dict, args, transforms=transforms)
    
    print("\n\t train_ds =",len(train_ds)," \t skippedImages:",skippedImages," \n\t len full_dict:",len(full_dict))
    #print("\n\t wr_dict:",full_dict)
    
    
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
    def __init__(self, full_dict, image_path, writer_dict, args, transforms=None):

        self.data_dict = full_dict
        self.image_path = image_path
        self.writer_dict = writer_dict
    
        self.transforms = transforms
        self.output_max_len = OUTPUT_MAX_LEN
        self.max_len = MAX_CHARS
        self.n_samples_per_class = 16
        self.indices = list(full_dict.keys())
        self.args = args
        
        if self.args.phos ==1 or self.args.phosc ==1:
        
            phoscClass = phosc_dataset(self.args,self.data_dict)
            #phoscClass = phosc_dataset.getPhosc(self.data_dict)

            if 1:#not os.path.isfile("./wordPhos.pkl"):
                self.wordPhosc = phoscClass.getPhosc()
                
                with open("./wordPhos1.pkl", 'wb') as file:
                    # Use pickle.dump() to write the dictionary to the file
                    pickle.dump(self.wordPhosc, file)            

                    print("\n\t new wordPhosc created")
                    
            else:
                with open("./wordPhos.pkl", 'rb') as file:
                    # Use pickle.load() to load the dictionary from the file
                    self.wordPhosc = pickle.load(file)    
                    print("\n\t old wordPhosc read")


            print("\n\t total in phosc/phoc dir is:",len(self.wordPhosc.keys()))
            

    def generate_random_blob_image(self,width, height, blob_min_size=20, blob_max_size=50):
        
        np.random.seed(100)
        
        image = Image.new('RGB', (width, height), (0,0,0))  # Create a black image
        draw = ImageDraw.Draw(image)

        # Randomly define the size of the blob
        blob_width = np.random.randint(blob_min_size, blob_max_size)
        blob_height = np.random.randint(blob_min_size, blob_max_size)

        # Randomly define the position of the blob around the center
        center_x = width // 2
        center_y = height // 2
        offset_x = np.random.randint(-width // 4, width // 4)
        offset_y = np.random.randint(-height // 4, height // 4)
        position = (center_x + offset_x, center_y + offset_y)

        # Ensure the blob stays within image boundaries
        position = (
            max(0, min(position[0], width - blob_width)),
            max(0, min(position[1], height - blob_height))
        )

        # Draw the white blob
        draw.ellipse([position, (position[0] + blob_width, position[1] + blob_height)], fill=(255, 255, 255))

        mask_image = Image.fromarray(np.array(image))


        return mask_image

    def __len__(self):
        return len(self.indices)
            
    def __getitem__(self, idx):
        
        """
            mask creation idea frapm callage diffusion 
        """
        

        image_name = self.data_dict[self.indices[idx]]['image']
        label = self.data_dict[self.indices[idx]]['label']
        
        wr_id = self.data_dict[self.indices[idx]]['s_id']
        wr_id = torch.tensor(self.writer_dict[wr_id]).to(torch.int64)
        
        if self.args.phos ==1 or self.args.phosc ==1:
            phoscLabel = self.wordPhosc[label]#.astype(np.float32)
        else:
            phoscLabel = "NeglectMe"

                
        #     parser.add_argument('--imgConditioned', type=int, default=1)
        
        word_embedding = label_padding(label, num_tokens) 
        word_embedding = np.array(word_embedding, dtype="int64")
        word_embedding = torch.from_numpy(word_embedding).long()   
    
        #print("\n\t word_embedding =",word_embedding.shape)
        
        #print("\n\t idx:",idx," \t image_name:",image_name) 
        
        #return  image_name,word_embedding, wr_id,label,phoscLabel
        
        if self.args.maskCreation == 1 and self.args.imgConditioned == 1:

            mask_image = self.generate_random_blob_image(256, 64)
            mask_image = mask_image.filter(ImageFilter.GaussianBlur(10))
            
            mask_image = np.array(mask_image)
            
            layer_image = Image.fromarray(mask_image.astype(np.uint8))
            mask_image = Image.fromarray(mask_image.astype(np.uint8))

            #logger.info(" mask_image =%d",mask_image.size)
            
            mask_image = self.transforms(mask_image)
            img_path = os.path.join(self.image_path, image_name+".png")
            
            image = Image.open(img_path).convert('RGB')
            image = self.transforms(image)
            return mask_image,image,image_name,word_embedding,wr_id,label,phoscLabel
            
            
        elif self.args.imgConditioned == 1:
            img_path = os.path.join(self.image_path, image_name+".png")
            
            image = Image.open(img_path).convert('RGB')
            image = self.transforms(image)
            mask_image = "noMask_image"
            return mask_image,image,image_name,word_embedding,wr_id,label,phoscLabel
        
        else:
            
            mask_image = "noMask_image"
            image = "nothing"
            return mask_image,image,image_name,word_embedding,wr_id,label,phoscLabel

            

class Diffusion:
    def __init__(self, noise_steps=600, beta_start=1e-4, beta_end=0.02, img_size=(64, 128), args=None):
        self.noise_steps = 600 #noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.beta = self.prepare_noise_schedule().to(args.device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        self.img_size = img_size
        self.box = []
        
        self.device = args.device

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t,args):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        Ɛ = torch.randn_like(x)
        
        #logger.info(" sqrt_alpha_hat.device:",sqrt_alpha_hat.device," x.device:",x.device," \t sqrt_one_minus_alpha_hat.device:",sqrt_one_minus_alpha_hat.device," Ɛ.device:",Ɛ.device)

        #return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ.to(args.device), Ɛ

        return x , Ɛ



    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))
        #return torch.randint(low=299, high=300, size=(n,))

             

    def sampling3(self,epoch,maskFlag,maskLatents,x_t,words,phoscLabels, model,model1, vae,emaOld,noiseInput, n, x_text, labels, args, mix_rate=None, cfg_scale=3):
        
        modelCall = 0
        
        if maskFlag:
            #print("\n\t args.device:",args.device," dtype=",x_t.dtype)
            maskLatents = maskLatents.to(args.device,dtype= x_t.dtype)
            #print("\n\t mask_image.shape:",mask_image.shape)
            
        
        #print("\n\t 1.words:",words)
        if emaOld==1:
            model = model1
        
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
                words = [x_text]*n

            for word in words:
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
            
            if 1:#noiseInput ==1:
                print("\n\t ro multiplication !!! ")
                x = x_t #* 0 #+ torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)

            #t = (torch.ones(n) * i).long().to(self.device)

            #predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
            
            print("\n\t self.noise_steps:",self.noise_steps)
            
            for i in reversed(range(1, self.noise_steps)):
                

                with open("./flagGen.txt","r") as f:
                    flag = int(f.read())
                
                
                if flag == 0:
                    print("\n\t flag exit!!!")
                    epoch = args.epochs+1
                    i = 0
                    break                
            
                t = (torch.ones(n) * i).long().to(self.device)
                
                #print("\n\t i:",i," flag =",flag)

                if args.fullSampling or ((i%(100)  ==0 or i%5==0 or i==self.noise_steps or i==(self.noise_steps-1) or (epoch>3 and i%(25) ==0) or (epoch>5 and i%(15) ==0) or (epoch>10 and i%(10) ==0) or epoch>50==0)):
                    
                    
                    """
                    if args.phosc ==1:
                        print("##############")
                        predicted_noise = model(x, phoscLabels,None, t, text_features, labels, mix_rate=mix_rate)
                    else:
                        predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                    """
                    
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
                        modelCall+=1
                        predicted_noise = model(x, phoscLabels,timesteps=t,context=text_features, y=labels)        
                    else:                
                        #predicted_noise = model(x,None,timesteps=t,context=text_features,y=labels)                    

                        predicted_noise = model(x, None, t, text_features, labels)

                    
                else:
                    print("\n\t no denoising!!!")
                    pass
                #allT.append(predicted_noise)
                try:
                    all_noises.append(predicted_noise.detach().cpu())  # Append the noise tensor to the list
                except Exception as e:
                    pass
                            
                if 0:#cfg_scale > 0:
                    pass
                    # uncond_predicted_noise = model(x, t, text_features, sid)
                    # predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
                    uncond_predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                    predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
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

        print("\n\t modelCall:",modelCall)


        allT = torch.stack(allT)
        allT = allT.squeeze(0)

        return 0,allX,allT

    
    """
        convert from latent to image
    """
    def latentToImage(self,x,vae):
        
        
        #print("\n\t 1.inside latentToImage x.shape:",x.shape)
        
        x = x.detach()
        
        latents = 1 / 0.18215 * x
        
        try:
            image = vae.decode(latents).sample
        except Exception as e:
            image = latents
            import torch.nn.functional as F

            image = F.interpolate(latents, size=(64, 256), mode='bilinear', align_corners=False)

    
        image = (image / 2 + 0.5).clamp(0, 1)
                            
        image = image.cpu().permute(0, 2, 3, 1).numpy()

        image = torch.from_numpy(image)

        image = image.permute(0, 3, 1, 2)

        #print("\n\t 2.inside latentToImage image.shape:",image.shape) # torch.Size([44, 3, 64, 256])

        return image
    
        """    
        if args.latent==True:
            latents = 1 / 0.18215 * x
            image = vae.decode(latents).sample

            image = (image / 2 + 0.5).clamp(0, 1)
                        
            allT1.append(image)
            
            image = image.cpu().permute(0, 2, 3, 1).numpy()
    
            image = torch.from_numpy(image)
            #x = image.permute(0, 3, 1, 2)
            allX1.append(image.permute(0, 3, 1, 2))
        """
     
    def masking(self,i,maskLatents,allMask_t_dilated):

        #print("\n\t 1.maskLatents =",maskLatents.shape," i:",i)
        
        maskLatents = torch.mean(maskLatents, dim=1, keepdim=True)  # Averaging over the channel dimension

        mask_t = (maskLatents > (1 - i/1000)).type(maskLatents.dtype) # So when t is high, most of the mask is 1 (fixed), but when t is low, most of the mask is 0 (variable)
        dilate_size = (int)(1.68*i/1000)
        #dilate_size = (int)(2*i /1000)

        mask_t_dilated = torch.nn.functional.max_pool2d(mask_t, dilate_size*2 + 1, stride=1, padding=dilate_size)
        
        #print("\n\t 2.mask_t_dilated =",mask_t_dilated.shape," i:",i)
        
        
        allMask_t_dilated.append(mask_t_dilated)
        
        #print("\n\t 2.mask_t_dilated =",mask_t_dilated.shape," i:",i," len:",len(allMask_t_dilated))
    
        
        
        """
        mask_image = mask_t_dilated.squeeze(1)
        print("\n\t 2.mask_t_dilated =",mask_t_dilated.shape)


        # Normalize to [0, 255] and convert to uint8
        mask_image = (mask_image - mask_image.min()) / (mask_image.max() - mask_image.min())  # Normalize to [0, 1]
        mask_image = (mask_image * 255).byte()  # Convert to [0, 255] and then to uint8

        # Convert tensor to PIL image
        mask_pil_image = transforms.ToPILImage()(mask_image.cpu())  # Convert to CPU and then to PIL format

        # Step 3: Save the image
        output_path = os.path.join("./imageDump/mask_t_dilated/", str(i)+"_"+"mask_t_dilated.png")
        mask_pil_image.save(output_path)

        """

        return mask_t_dilated,allMask_t_dilated


    def sampling4(self,epoch,box,maskFlag,maskLatents,x_t,latents,words,phoscLabels, model,model1, vae,emaOld,noiseInput, n, x_text, labels, args, mix_rate=None, cfg_scale=3):
        
        modelCall = 0
        
        allAttenMapsDict = None

        if maskFlag:
            #print("\n\t args.device:",args.device," dtype=",x_t.dtype)
            maskLatents = maskLatents.to(args.device,dtype= x_t.dtype)
            #print("\n\t mask_image.shape:",mask_image.shape)
            
        
        #print("\n\t 1.words:",words)
        if emaOld==1:
            model = model1
        
        noise_dict = {}#collections.defaultdict(list)
        model.eval()
        tensor_list = []
        all_noises = []
        allX = []  # predicted images
        allT = []  # original        

        allX1 = []  # predicted images
        allT1 = []  # original        
        allMask_t_dilated = []
        
        allImages = []
        #if mix_rate is not None:
         #   print('mix rate', mix_rate)
         
         
        # Load the noise dictionary if it exists
        try:
            noise_dict = {}
            #noise_dict = torch.load('noise_dict.pt')
        except FileNotFoundError:
            noise_dict = {}
         
        
        with torch.enable_grad():
            
            
            if len(x_text)>1:
                x_text = list(x_text)
            else:
                words = [x_text]*n

            for word in words:
                transcript = label_padding(word, num_tokens) #self.transform_text(transcript)
                word_embedding = np.array(transcript, dtype="int64")
                word_embedding = torch.from_numpy(word_embedding).long()#float()
                tensor_list.append(word_embedding)
            text_features = torch.stack(tensor_list)
            text_features = text_features.to(args.device)

            if 0:
                
                if args.latent == True:
                    
                    if 0:#args.boxLoss:
                        x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8))
                        x = x.to(args.device)
                        x = x.requires_grad_(True)
                        """                    
                        for param in model.parameters():
                            param.requires_grad = False
                        """
                    else:
                        print("\n\t random noise generated to start")
                        logger.info('random noise generated to start!!!')
                        x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
                        
                    
                else:
                    x = torch.randn((n, 3, self.img_size[0], self.img_size[1])).to(args.device)
                
                if 0:#noiseInput ==1:
                    #print("\n\t ro multiplication !!! ")
                    x = x_t #* 0 #+ torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
                    
                    if 0:#args.boxLoss:
                        x = x.requires_grad_(True)
                #t = (torch.ones(n) * i).long().to(self.device)

                #predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                
                print("\n\t self.noise_steps:",self.noise_steps)
                
                for i in reversed(range(1, self.noise_steps)):
                    
                    #print("\n\t i:",i)
                    with open("./flagGen.txt","r") as f:
                        flag = int(f.read())
                    
                    
                    if flag == 0:
                        print("\n\t flag exit!!!")

                        epoch = args.epochs+1
                        i = 0
                        break                
                
                    t = (torch.ones(n) * i).long().to(self.device)
                    
                    #print("\n\t i:",i," flag =",flag)

                    if args.fullSampling or ((i%(100)  ==0 or i%5==0 or i==self.noise_steps or i==(self.noise_steps-1) or (epoch>3 and i%(25) ==0) or (epoch>5 and i%(15) ==0) or (epoch>10 and i%(10) ==0) or epoch>50==0)):
                        
                        
                        """
                        if args.phosc ==1:
                            print("##############")
                            predicted_noise = model(x, phoscLabels,None, t, text_features, labels, mix_rate=mix_rate)
                        else:
                            predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                        """
                        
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
                            modelCall+=1
                            predicted_noise = model(x, phoscLabels,timesteps=t,context=text_features, y=labels) 
                                                
                                
                        else:                
                            #predicted_noise = model(x,None,timesteps=t,context=text_features,y=labels)                    

                            #predicted_noise = model(x, None, t, text_features, labels)

                            if args.attentionMaps == 1 and args.charImages == 0 and args.charLevelEmb == 0:
                                #predicted_noise,attn1,attn2,attn3 = model(x,"no_wrdChrWrStyl",original_images=None,timesteps=t,context=text_features,y=labels,charContextImages=charJoinImg)
                                #wrdChrWrStyl = None
                                #predicted_noise,attn1,attn2,attn3 = model(x_t,0, original_images=None, timesteps=t, context=text_features, y=labels)

                                predicted_noise,att1,att2,att3 = model(x_t,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=s_id)



                                #print("\n\t 1.predicted_noise *=",predicted_noise.shape)                            
                                #print("\n\t 2.attn1.shape*:",attn1.shape,"\t attn2.shape:",attn2.shape,"\t attn3.shape:",attn3.shape)
                                
                            elif args.attentionMaps == 1 and args.charLevelEmb == 1 and args.charImages == 0:
                                wrdChrWrStyl = None
                                
                                #print("\n\t calling from here")
                                predicted_noise,att1,att2,att3 = model(x_t,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=labels)
                                print("\n\t 2.attn1.shape*:",att1.shape,"\t attn2.shape:",att2.shape,"\t attn3.shape:",att3.shape)
            
                            else:
                                
                                if args.attentionMaps == 0 and args.ocrTraining == 0:
                                    wrdChrWrStyl = None
                                    predicted_noise = model(x_t,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=labels)
                                else:
                                    predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x, phoscLabels,timesteps=t,context=text_features, y=labels)
                                    
                                #print("\n\t 2.attn1.shape*:",attn1.shape,"\t attn2.shape:",attn2.shape,"\t attn3.shape:",attn3.shape," predicted_noise:",predicted_noise.requires_grad," context.requires_grad:",context.requires_grad)

                                #predicted_noise.requires_grad_(False)
                                #attn1.requires_grad_(False)
                                #attn3.requires_grad_(False)
                                                            
                                if 0:#args.boxLoss:
                                    
                                    """
                                        here boxLoss will be calculated
                                    """
                                    
                                    #pass
                                    
                                    attention_store = [attn1,attn2,attn3]
                                    indices_to_alter = [0]
                                    max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y = aggregate_and_get_max_attention_per_token(box,allAttenMapsDict,attention_store,indices_to_alter)

                                    if i < 100:
                                        _, loss = compute_loss(max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y)

                                        print("\n\t 11...loss =",loss," loss.requires_grad:",loss.requires_grad," x.requirs_grad:",x.requires_grad," i:",i)
                                        x = update_latent(x, loss, 20)
                        
                    else:
                        print("\n\t no denoising!!!")
                        pass
                    #allT.append(predicted_noise)
                    try:
                        all_noises.append(predicted_noise.detach().cpu())  # Append the noise tensor to the list
                    except Exception as e:
                        pass
                                
                    if 0:#cfg_scale > 0:
                        pass
                        # uncond_predicted_noise = model(x, t, text_features, sid)
                        # predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
                        uncond_predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                        predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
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
                

                if args.latent==True:
                    latents = 1 / 0.18215 * x
                    image = vae.decode(latents).sample

                    image = (image / 2 + 0.5).clamp(0, 1)
                                
                    allT.append(image)
                    
                    if 0:#args.boxLoss:
                        image = image.cpu().permute(0, 2, 3, 1).detach().numpy()
                    else:
                        image = image.cpu().permute(0, 2, 3, 1).numpy()
            
                    image = torch.from_numpy(image)
                    #x = image.permute(0, 3, 1, 2)
                    allX.append(image.permute(0, 3, 1, 2))

                else:
                    x = (x.clamp(-1, 1) + 1) / 2
                    x = (x * 255).type(torch.uint8)

            
                #x= x+x1
                args.fullSampling = 1
                
                xOld = x
                
                if args.boxLoss:
                                        
                    for param in model.parameters():
                        param.requires_grad = True
                    
                    x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
                    x = x.requires_grad_(True)
            
            
            attn1_10,attn2_10,attn3_10 = None,None,None
            """
                #########################################################
                next denoising steps starts here
            """
            torch.manual_seed(100)  # You can use any integer value here


            if args.latent == True:
                
                if args.boxLoss:
                    x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8))
                    x = x.to(args.device)
                    x = x.requires_grad_(True)
                    """                    
                    for param in model.parameters():
                        param.requires_grad = False
                    """
                else:
                    print("\n\t random noise generated to start")
                    logger.info('random noise generated to start!!!')
                    x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
                    
                
            else:
                x = torch.randn((n, 3, self.img_size[0], self.img_size[1])).to(args.device)



            #x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)

            for i in reversed(range(1, self.noise_steps)):
                
                #print("\n\t resampling !!!!")
                with open("./flagGen.txt","r") as f:
                    flag = int(f.read())
                
                
                if flag == 0:
                    print("\n\t flag exit!!!")

                    epoch = args.epochs+1
                    i = 0
                    break                
            
            
                t = (torch.ones(n) * i).long().to(self.device)

                #init_latents_proper , _ = self.noise_images(latents,598,args)

                init_latents_proper = latents #self.noise_images(latents, t,args)


                #print("\n\t init_latents_proper.shape:",init_latents_proper.shape)
                
                #print("\n\t i:",i," flag =",flag)

                
                if args.fullSampling or ((i%(100)  ==0 or i%5==0 or i==self.noise_steps or i==(self.noise_steps-1) or (epoch>3 and i%(25) ==0) or (epoch>5 and i%(15) ==0) or (epoch>10 and i%(10) ==0) or epoch>50==0)):
                    
                    
                    if args.phosc ==1 or args.phos ==1:
                                                                        
                        mask = text_features != 52

                        count_52 = (~mask).sum(dim=1)

                        mask = mask.unsqueeze(2).repeat(1, 1, 2)

                        modelCall+=1
                        predicted_noise = model(x, phoscLabels,timesteps=t,context=text_features, y=labels)        
                    else:                
                        
                        #print("\n\t usinmg the mask latent!!!",labels)
                        x = x #+ 0.0001 * (maskLatents)
                        
                        if 0:#i % 3==0 or i>300:
                            predicted_noise = model(x, None, t, text_features, labels)
                        else:
                            
                            randWrite = 0 #random.randint(0,100)
                            #print("\n\t randWrite =",randWrite)
                                                        
                            if args.attentionMaps == 1 and args.charLevelEmb == 0 and args.charImages == 0:
                                #predicted_noise,attn1,attn2,attn3 = model(x,"no_wrdChrWrStyl",original_images=None,timesteps=t,context=text_features,y=labels,charContextImages=charJoinImg)
                                
                                predicted_noise,attn1,attn2,attn3 = model(x,0, original_images=None, timesteps=t, context=text_features, y=labels+randWrite)
                                #predicted_noise,attn1,attn2,attn3 = model(x_t,0, original_images=None, timesteps=t, context=text_features, y=labels)

                                """
                                print("\n\t 1.predicted_noise **=",predicted_noise.shape)                            
                                print("\n\t 2.attn1.shape*:",attn1.shape,"\t attn2.shape:",attn2.shape,"\t attn3.shape:",attn3.shape)
                                """
                                
                            elif args.attentionMaps == 1 and args.charLevelEmb == 1 and args.charImages == 0:
                                wrdChrWrStyl = None
                                
                                #print("\n\t calling from here")
                                predicted_noise,att1,att2,att3 = model(x,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=labels)
                                print("\n\t 22.attn1.shape*:",att1.shape,"\t attn2.shape:",att2.shape,"\t attn3.shape:",att3.shape)

                            else:
                                
                                if args.attentionMaps == 0 and args.ocrTraining == 0:
                                    #predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x_t,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=labels+randWrite)
                                    predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(i,x,original_images=latents,timesteps=t,context=text_features,y=labels+randWrite,words=words)

                                else:
                                    predicted_noise,attn1,attn2,attn3 = model(x, None, t, text_features, labels+randWrite)

                                
                                #print("\n\t 2.attn1.shape**:",attn1.shape,"\t attn2.shape:",attn2.shape,"\t attn3.shape:",attn3.shape)
                                #print("\n\t 2.attn1.requires_grad:",attn1.requires_grad,"\t attn2.requires_grad:",attn2.requires_grad,"\t attn3.requires_grad:",attn3.requires_grad," predicted_noise.requires_grad:",predicted_noise.requires_grad)
                                
                                #predicted_noise = model(x,0, original_images=None, timesteps=t, context=text_features, y=labels+randWrite)                
                                
    
                                #if i ==10:
                                #attn1_10,attn2_10,attn3_10 = deepcopy(attn1),deepcopy(attn2),deepcopy(attn3)
                                
                            if args.boxLoss:
                                
                                """
                                    here boxLoss will be calculated
                                """
                                
                                #pass
                                

                                if i < 100:
                                    
                                    attention_store = [attn1,attn2,attn3]
                                    indices_to_alter = [0] # its charater index
                                    attention_store_indx = 1 # its attention map options are in:0, mid:1, out:2
                                    max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y = aggregate_and_get_max_attention_per_token(box,allAttenMapsDict,attention_store,attention_store_indx,indices_to_alter)
                                    _, loss1 = compute_loss(max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y)

                                    attention_store_indx = 0 # its attention map options are in:0, mid:1, out:2
                                    max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y = aggregate_and_get_max_attention_per_token(box,allAttenMapsDict,attention_store,attention_store_indx,indices_to_alter)
                                    _, loss0 = compute_loss(max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y)

                                    attention_store_indx = 2 # its attention map options are in:0, mid:1, out:2
                                    max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y = aggregate_and_get_max_attention_per_token(box,allAttenMapsDict,attention_store,attention_store_indx,indices_to_alter)
                                    _, loss2 = compute_loss(max_attention_per_index_fg, max_attention_per_index_bg, dist_x, dist_y)
                                    
                                    loss = loss0+loss1+loss2

                                    print("\n\t 11...loss =",loss," loss.requires_grad:",loss.requires_grad," x.requirs_grad:",x.requires_grad," context.requires_grad:",context.requires_grad," i:",i)
                                    
                                    if args.noiseEmb:
                                        x = update_latent(x,context, loss, 20) 
                                    elif args.textEmb:
                                        context = update_latent(x,context, loss, 20) 

                else:
                    print("\n\t no denoising!!!")
                    pass
                #allT.append(predicted_noise)
                try:
                    all_noises.append(predicted_noise.detach().cpu())  # Append the noise tensor to the list
                except Exception as e:
                    pass
                            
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
                    
                if 0:#i%10  == 0:
                    x = (0.1/7) * xOld + 1.000 * x
                
                #x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise

                
                if 1:#i >= 598:
                    maskLatents,allMask_t_dilated = self.masking(i,maskLatents,allMask_t_dilated)

                    #print("\n\t maskLatents.shape:",maskLatents.shape)
                    
                    
                    if 0:#i  < 590:
                        #print("\n\t shift:",i)
                        shift_amount = 1
                        maskLatents[:, :, :, :-shift_amount] = maskLatents[:, :, :, shift_amount:]


                    #latents_x = init_latents_proper * maskLatents + x * ()

                    if 0:
                        x = 0.12 * init_latents_proper * maskLatents + x * (1 - maskLatents) 

                    #x = 0.001 * init_latents_proper + x #* (1 - maskLatents) 

                
                if i ==1 or i ==0:
                    latents_x0 = x
                elif i == 598 or i == 5:
                    latents_x599 = x
                    

            """
                converting mask latents to images
            """
            
            """
                disable gradients
            """
            
            if args.boxLoss:                                
                for param in model.parameters():
                    param.requires_grad = False
                
                #x = x.requires_grad_(False)
                #latents_x0 = latents_x0.requires_grad_(False)
                #latents_x599 = latents_x599.requires_grad_(False)
                 
            # x_t, noise = diffusion.noise_images(latents, t,args)
            mask_t_dilated1 = self.latentToImage(allMask_t_dilated[-1],vae)
            mask_t_dilated0 = self.latentToImage(allMask_t_dilated[0],vae)

            latents_x0 = self.latentToImage(latents_x0,vae)
            latents_x599 = self.latentToImage(latents_x599,vae)

            #model.train()
            if args.latent==True:
                latents = 1 / 0.18215 * x
                image = vae.decode(latents).sample

                image = (image / 2 + 0.5).clamp(0, 1)
                            
                allT1.append(image)
                
                #image = image.cpu().permute(0, 2, 3, 1).numpy()
                
                if args.boxLoss:
                    image = image.cpu().permute(0, 2, 3, 1).detach().numpy()
                else:
                    image = image.cpu().permute(0, 2, 3, 1).numpy()

                image = torch.from_numpy(image)
                #x = image.permute(0, 3, 1, 2)
                allX1.append(image.permute(0, 3, 1, 2))

            else:
                x = (x.clamp(-1, 1) + 1) / 2
                x = (x * 255).type(torch.uint8)

        print("\n\t modelCall:",modelCall)


        try:
            allT = torch.stack(allT)
            allT = allT.squeeze(0)
        except Exception as e:
            pass

        try:
            allT1 = torch.stack(allT1)
            allT1 = allT1.squeeze(0)
        except Exception as e:
            pass
            

        if args.attentionMaps ==0:
            #return 0,allX,allT,allX1,allT1,mask_t_dilated0,mask_t_dilated1,latents_x0,latents_x599,attn1_10,attn2_10,attn3_10,allAttenMapsDict
            return 0,allX,allT,allX1,allT1,mask_t_dilated0,mask_t_dilated1,latents_x0,latents_x599,attn1,attn2,attn3,allAttenMapsDict,context

            # attn1,attn2,attn3
        elif args.attentionMaps ==1:
            #return 0,allX,allT,allX1,allT1,mask_t_dilated0,mask_t_dilated1,latents_x0,latents_x599,"Noattn1","Noattn2","Noattn3",allAttenMapsDict
            return 0,allX,allT,allX1,allT1,mask_t_dilated0,mask_t_dilated1,latents_x0,latents_x599,att1,att2,att3,allAttenMapsDict,context


    #   sampling5(      model, vae,latents, x_text,n, words, labels, args)
    #            (self, args,model, vae,latents,wordLabel,len(s_id), s_id,None)
    def sampling5(self, args,model, vae,latents,x_text,n,labels,iamNone):
        #print("\n\t sampling!!!")
        model.eval()
        tensor_list = []
        
        allX = []  # predicted images
        allT = []  # original        

        allX1 = []  # predicted images
        allT1 = []  # original        
        
        #if mix_rate is not None:
         #   print('mix rate', mix_rate)
         
        words = ['text', 'getting', 'prop','t','e','x','t', 'g','e','t','i','n','g', 'p','r','o','A',"n","i","k","e","t"]
        #words = ['t','e','x','t', 'g','e','t','i','n','g', 'p','r','o','A',"n","i","k","e","t","M","a","y","u","A","a","y","U",]
        
        random.shuffle(words)
        words = words[:-10]
        import string

        with torch.no_grad():
            
            if len(x_text)>1:
                words = list(x_text)
            else:
                words = [x_text]*n
            
            print("\n\t 1.words =",words," \t n:",n)
            for word in words:
                transcript = label_padding(word, num_tokens) #self.transform_text(transcript)
                #print("\n\t word:",transcript)
                
                word_embedding = np.array(transcript, dtype="int64")
                word_embedding = torch.from_numpy(word_embedding).long()#float()
                tensor_list.append(word_embedding)
            text_features = torch.stack(tensor_list)
            text_features = text_features.to(args.device)
            
            if args.latent == True:
                x = torch.randn((n, 4, self.img_size[0] // 8, self.img_size[1] // 8)).to(args.device)
            else:
                x = torch.randn((n, 3, self.img_size[0], self.img_size[1])).to(args.device)
            
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                t = (torch.ones(n) * i).long().to(self.device)
                
                #predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)

                s_id = labels #torch.ones(text_features.shape[0], dtype=torch.int).to(self.device)
                
                if args.wrdChrWrStyl ==0:
                    wrdChrWrStyl = None
                    #print("\n\t 1 sampling")
                    #print("\n\t 00.text_features.device:",text_features.device)

                    if args.attentionMaps==1:
                        
                        print("\n\t x.shape:",x.shape,"\t latents.shape:",latents.shape,"\t text_features.shape:",text_features.shape,"\t s_id.shape:",s_id.shape)
                        
                        
                        try:
                            #predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=s_id)
                            predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x,original_images=latents,timesteps=t,context=text_features,y=s_id)

                        except Exception as e:
                            predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x,original_images=latents,timesteps=t,context=text_features,y=s_id)
                            
                    elif args.attentionMaps==0:
                        #predicted_noise = model(x,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=s_id)
                        predicted_noise,attn1,attn2,attn3,allAttenMapsDict,context = model(x,original_images=latents,timesteps=t,context=text_features,y=s_id)

                    #print("\n\t 1.predicted_noise =",predicted_noise.shape,attn1.shape,attn2.shape,attn3.shape)
                                        
                elif args.wrdChrWrStyl ==1:
                    #print("\n\t 2")

                    predicted_noise = model(x,wrdChrWrStyl,original_images=latents,timesteps=t,context=text_features,y=s_id)
                    #print("\n\t 1.predicted_noise =",predicted_noise.shape)

                if 0:#cfg_scale > 0:
                    # uncond_predicted_noise = model(x, t, text_features, sid)
                    # predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
                    #uncond_predicted_noise = model(x, None, t, text_features, labels, mix_rate=mix_rate)
                    #predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)
                    pass
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
                
        #model.train()
        if args.latent==True:
            latents = 1 / 0.18215 * x
            image = vae.decode(latents).sample

            image = (image / 2 + 0.5).clamp(0, 1)
            
            allT1.append(image)

            image = image.cpu().permute(0, 2, 3, 1).numpy()
    
            image = torch.from_numpy(image)
            x = image.permute(0, 3, 1, 2)
        else:
            x = (x.clamp(-1, 1) + 1) / 2
            x = (x * 255).type(torch.uint8)
            
        path = "/cluster/datastore/aniketag/allData/syntheticData/train/delMe/maps/new3/try/"+words[0]+".png"
        grid = torchvision.utils.make_grid(x)
        
        if args.latent == True:
            im = torchvision.transforms.ToPILImage()(grid)
        else:
            ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
            im = Image.fromarray(ndarr)
        
        print("\n\t path:",path," images.shape:",im.size)
        im.save(path)

        return x,allT1,context

"""
        if args.attentionMaps ==1:
            return 0,allX,allT,attn1,attn2,attn3
        elif args.attentionMaps ==0:
            return 0,allX,allT,0,0,0


"""



def makeDir(dumpPath):
    if not os.path.isdir(dumpPath):
        os.mkdir(dumpPath)



"""

source /cluster/datastore/aniketag//allEnv/newDiffusion/bin/activate
cd /cluster/datastore/aniketag/newWordStylist/WordStylist/
python3 regenerateFromtrain2.py &>./logs/OovAllWritersTrainSet4.txt

"""

def train(diffusion, model,net, ema, ema_model,ema_model1, vae, optimizer, mse_loss, loader, num_classes, vocab_size, transforms, args):
    #model.eval()
    del model
    print('Data generation started....')
    
    tick = time.time()

    allAcceptedImages = dict()

    #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//ocrGen//"
    
    #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//exp//sameWriterRepalce2//"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet1/"
    
    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet2/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet3/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet5/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet1/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet2/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet4/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet5/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//CVLOovAllWritersTrainSet1/"

    #dumpPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//randomExp/"

    #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//icprRebuitalWordStylist1/"

    dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train//delMe/maps/"


    if args.boxLoss:
        
        """
            assuming there r 4 characters and its expected locations
        """
        #box = [[0,20,35,55],[40,20,75,55],[80,20,105,55],[110,20,140,55]]
        #box = [[0,20,35,55]]
        box = [[0,10,15,55]]

    else:
        box = [[]]
    
    
    for epoch in range(args.epochs):
        
        print('\n\t Epoch:', epoch)

        writerDumpPath = dumpPath#+"//"+str(epoch)+"//"/cluster/datastore/aniketag/allData/syntheticData/train/icpr/wordStylistAuthorModel1
        if not os.path.isdir(writerDumpPath):
            os.mkdir(writerDumpPath)                                                            
            
            print("\n\t writerDumpPath:",writerDumpPath)
        
        with open("./flagGen.txt","r") as f:
            flag = int(f.read())
        
        
        if flag == 0:
            epoch = args.epochs+1
            print("\n\t flag exit!!!")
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
                
        for i, (mask_image,images,image_name,word, s_id, wordLabel,phoscLabels) in enumerate(pbar):
            
            
            #print("\n\t epoch:",epoch," \t i:",i,"\t image_name:",image_name,"\t word:",word," \t s_id:",s_id,"\t wordLabel:",wordLabel) #,"\t phoscLabels:",phoscLabels)

            #imgs = deepcopy(images)
            
            with open("./flagGen.txt","r") as f:
                flag = int(f.read())
            
            
            if flag == 0:
                print("\n\t flag exit!!!")
                epoch = args.epochs+1
                break

            #print("\n\t i:",i," flag =",flag," mask_image.shape:",mask_image.shape)
            #print("\n\t i:",i," flag =",flag," mask_image.shape:",mask_image.shape," type:",type(mask_image))

            """
            # Iterate through each tensor in the batch and save as an image
            for i in range(mask_image.shape[0]):
                img_array = mask_image[i].permute(1, 2, 0).numpy()  # Change shape from [3, 64, 256] to [64, 256, 3]
                img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min())  # Normalize to [0, 1]
                img_array = (img_array * 255).astype(np.uint8)  # Convert to [0, 255] and then to uint8
                
                img = Image.fromarray(img_array)
                img.save(os.path.join("/cluster/datastore/aniketag/allData/syntheticData/train/delMe/noised/", f"mask_image_{i}.png"))

                #print(f"Saved mask_image_{i}.png with shape: {img_array.shape} and type: {type(img)}")

            """

            text_features = word.to(args.device)
            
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
                        
            s_id = s_id1.to(args.device)
            
            if args.latent == True and args.vaeFromDict !=1: # 
                #print("\n\t  *** latents")
                print("\n\t images.shape:",images.shape)
                latents = vae.encode(images.to(torch.float32).to(args.device)).latent_dist.sample()
                latents = latents * 0.18215
                #latents = latents
                latents = latents.to(args.device)
 
            if args.latent == True and args.vaeFromDict !=1 and args.maskCreation: # 
                #print("\n\t  *** latents")
                maskLatents = vae.encode(mask_image.to(torch.float32).to(args.device)).latent_dist.sample()
                maskLatents = maskLatents * 0.18215
                #latents = latents
                maskLatents = maskLatents.to(args.device)
                print("\n\t maskLatents.shape:",maskLatents.shape)
            
            t = diffusion.sample_timesteps(s_id.shape[0]).to(args.device)
            
            #print("\n\t latents:",latents.device)
            
            x_t, noise = diffusion.noise_images(latents, t,args)

            #logger.info("\n\t x_t.shape shape:%d",x_t.shape," latents:%d:",latents.shape)
            
            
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
                noiseInput = 0 
                emaOld = 0
                #x_t = None
                #ema_sampled_images,allImages,allTensors = diffusion.sampling3(x_t,wordLabel, ema_model,ema_model1, vae,emaOld,noiseInput, n=len(s_id), x_text=wordLabel, labels=s_id, args=args)
                #ema_sampled_images,allImages,allTensors = diffusion.sampling3(epoch,x_t,wordLabel,phoscLabels, ema_model,ema_model1, vae,emaOld,noiseInput, n=len(s_id), x_text=wordLabel, labels=s_id, args=args)
                
                #maskFlag = 0
                #ema_sampled_images,allImages,allTensors = diffusion.sampling3(epoch,maskFlag,maskLatents,x_t,wordLabel,phoscLabels, ema_model,ema_model1, vae,emaOld,noiseInput, n=len(s_id), x_text=wordLabel, labels=s_id, args=args)

                maskFlag = 1
                
                if 0:
                    #                              sampling5(model, vae,latents,x_text,n,labels, args) n=len(s_id), x_text=wordLabel, labels=s_id, args=args
                    tempX,allImages1 = diffusion.sampling5(args,ema_model, vae,latents, wordLabel,len(s_id), s_id,None)
                    orgImg1 = None
                #sampled_ema = save_images(writerDumpPath,orgImg1,tempImage, os.path.join(writerDumpPath+"/new3/", writeImgName),args, writeImgName)

                #print("\n\t tempX.shape:",tempX.shape)
                
                if 0:
                    sampled_ema = save_images(writerDumpPath,tempImage, os.path.join(writerDumpPath+"/new3/", writeImgName),args)#, writeImgName)

                #sampled_ema = save_images(writerDumpPath,orgImg,tempImage, os.path.join(writerDumpPath+"/new3/", writeImgName),args, writeImgName)

                if 1:
                    ema_sampled_images,allImages,allTensors,allImages1,allTensors1,allMask_t_dilated0,allMask_t_dilated1,latents_x0,latents_x599,attn1,attn2,attn3,allAttenMapsDict,context = diffusion.sampling4(epoch,box,maskFlag,maskLatents,x_t,latents,wordLabel,phoscLabels, ema_model,ema_model1, vae,emaOld,noiseInput, n=len(s_id), x_text=wordLabel, labels=s_id, args=args)

                    allWords = list(wordLabel)

                    print("\n\t context.shape:",context.shape," wordLabel:",wordLabel)

                    if 1:
                        

                        # Assuming context has shape [batch_size, seq_len, 320]
                        batch_size, seq_len, embedding_dim = context.shape
                        # /cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/newExpModels
                        # Loop over each word (i)
                        for i in range(batch_size):
                            currWord = allWords[i]  # The actual word corresponding to the i-th embedding
                            word_len = len(currWord)  # Actual length of the word
                            print("\n\t currWord =", currWord, " i:", i)

                            # Loop over each character in the ith word
                            for m in range(seq_len):
                                # If m exceeds the actual word length, move to the next word
                                if m >= word_len:
                                    print(f"\n\t Reached end of currWord ({currWord}), moving to the next word.")
                                    break

                                # Get the m-th character of the i-th word
                                currChar = currWord[m]
                                print(f"\n\t currWord = {currWord} \t currChar = {currChar} char = {m} i = {i}")

                                # Get the m-th character vector of the i-th word
                                vector_i_m = context[i, m, :]  # shape: [320]

                                # Normalize vector_i_m
                                vector_i_m_norm = (vector_i_m - vector_i_m.mean()) / vector_i_m.std()

                                # Now compute the correlation with characters from all other words (i' != i)
                                for i_prime in range(batch_size):
                                    if i_prime <= i:
                                        continue  # Skip if i_prime <= i, to avoid self-comparison and duplicates

                                    newWord = allWords[i_prime]
                                    newWord_len = len(newWord)
                                    #print(f"\n\t 2nd Word = {newWord} (i_prime: {i_prime})")

                                    # Loop over all characters (j) in the i'-th word, respecting its actual length
                                    
                                    print("\n")
                                    for j in range(min(newWord_len, seq_len)):
                                        vector_i_prime_j = context[i_prime, j, :]  # shape: [320]

                                        # Normalize vector_i_prime_j
                                        vector_i_prime_j_norm = (vector_i_prime_j - vector_i_prime_j.mean()) / vector_i_prime_j.std()

                                        # Compute correlation as the dot product of the normalized vectors
                                        correlation = torch.dot(vector_i_m_norm, vector_i_prime_j_norm) / embedding_dim

                                        secondChar = newWord[j]
                                        print(f"Correlation between char '{currChar}' (from word '{currWord}') and char '{secondChar}' (from word '{newWord}'): {correlation.item()}")

                                    # If the newWord is shorter than seq_len, print "noChar" for remaining indices
                                    
                                    """
                                    if newWord_len < seq_len:
                                        for j in range(newWord_len, seq_len):
                                            print(f"\n\t 2nd Word = {newWord} noChar at position {j}")
                                    """
                            # If currWord is shorter than seq_len, print "noChar" for remaining indices
                            if word_len < seq_len:
                                for m in range(word_len, seq_len):
                                    print(f"\n\t currWord = {currWord} noChar at position {m}")

                    
                      


                #print("\n\t after sampling4:",attn1.shape,attn2.shape,attn3.shape)
                #continue
                
                
                if args.savedOcrImages:
                                        
                    #dumpPath = args.save_path+str(epoch)+"//" #+ wordLabel[tempIndx]
                    #dumpPath = args.save_path+str(0)+"//" 
                    #dumpPath = "/cluster/datastore/aniketag/allData/syntheticData/train/norwegian/batch2/"#savePath1+str(0)+"//"
                    
                    if not os.path.isdir(dumpPath):
                        os.mkdir(dumpPath)                                                    
                    
                    print("\n\t writing images at location:",writerDumpPath)
                    logger.info("\n\t writing images at location: %s", writerDumpPath)
                    """
                    imageDumping(latents_x0,imgs,s_id,wordLabel,image_name,args,dumpPath,writerDumpPath+"/latents/",insertTag="_latentsX0_")
                    imageDumping(latents_x599,imgs,s_id,wordLabel,image_name,args,dumpPath,writerDumpPath+"/latents/",insertTag="_latentsX599_")

                    imageDumping(allMask_t_dilated0,imgs,s_id,wordLabel,image_name,args,dumpPath,writerDumpPath+"/noised/",insertTag="_mask0_")
                    imageDumping(allMask_t_dilated1,imgs,s_id,wordLabel,image_name,args,dumpPath,writerDumpPath+"/noised/",insertTag="_mask1_")

                    print("\n\t allMask_t_dilated0.shape:",allMask_t_dilated0[0].shape,"\t allMask_t_dilated1.shape:",allMask_t_dilated1[0].shape)
                    
                    print("\n\t maskDumping complete!!!")
                    """

                    for imageNo,ema_sampled_images1 in enumerate(allImages1):# allImages[-1:]
                        
                        """
                            take images into batch one by one
                        """
                        
                        gt = []
                        
                        
                        for tempIndx,tempImage in enumerate(ema_sampled_images1):
                            
                            #writeImgName = f"{image_name[tempIndx]}_{wordLabel[tempIndx]}_{i}__{epoch}_{str(imageNo)}_{t[tempIndx]}.png" # last 0 is for non random noise based generation, noise is image generated from forward process

                            print("\n\t tempIndx:",tempIndx,"\t tempImage.shape:",tempImage.shape)
                            print("\n\t s_id:",s_id," len((allImages1)):",len((allImages1)))
                            writerID = str(s_id[tempIndx].item())
                            txt = wordLabel[tempIndx]
                            imgNameWrite = image_name[tempIndx] 
                            imgNameWrite = imgNameWrite.split(".png")[0]
                            imgNameWrite = imgNameWrite+writerID 
                            
                            writeImgName = f"{imgNameWrite}_{txt}_{writerID}_{str(tempIndx)}_2.png" # last 0 is for non random noise based generation, noise is image generated from forward process
                            
                            #print("\n\t writeImgName:",writeImgName," .shape",tempImage.shape," tempIndx:",tempIndx," writing:",os.path.join(dumpPath, writeImgName))
                            gt.append([dumpPath+writeImgName,wordLabel[tempIndx]])
                            
                            if args.dumpOrg == 1:
                                orgImg = images[tempIndx]
                                save_imagesOrg(orgImg,writeImgName,args)

                            else:
                                orgImg = None
                            
                            try:
                                l1 = allAttenMapsDict["input"]
                                l2 = allAttenMapsDict["mid"]
                                l3 = allAttenMapsDict["output"]
                                
                                print("\n\t l1:",len(l1),"\n\t l2:",len(l2),"\n\t l3:",len(l3))
                                
                                try:
                                    print("\n\t l1[0].shape:",len(l1[0].shape),"\n\t l2[0].shape:",len(l2[0].shape),"\n\t l3[0].shape:",len(l3[0].shape))
                                except Exception as e:
                                    print("\n\t l2[0].shape:",l2[0].shape,"\n\t l3[0].shape:",l3[0].shape)
                                                        
                            except Exception as e:
                                print("\n\t exception here!!!")
                                pass                                                    
                                  
                            sampled_ema = save_images1(writerDumpPath,tempImage, os.path.join(writerDumpPath+"/new3/try/", writeImgName),args, writeImgName)
                            
                            if 1:
                                sampled_ema = save_Attention(writeImgName,txt,tempIndx,sampled_ema,attn1,attn2,attn3,writerDumpPath,tempImage, os.path.join(writerDumpPath, writeImgName), args)
                            #             save_Attention(writeImgName,txt, tempIndx, currImg, attn1, attn2, attn3, dumpPath, images, path, args)
                            
                            #             save_images(dumpPath,orgImgs,images, path, args, writeImgName,**kwargs)                            
                            
                            #             save_images(dumpPath,orgImgs,images, path, args, writeImgName,**kwargs)
                            
                            """
                            img_array = mask_image[i].permute(1, 2, 0).numpy()  # Change shape from [3, 64, 256] to [64, 256, 3]
                            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min())  # Normalize to [0, 1]
                            img_array = (img_array * 255).astype(np.uint8)  # Convert to [0, 255] and then to uint8
                            
                            img = Image.fromarray(img_array)
                            
                            #print("\n\t ***")
                            img.save(os.path.join("/cluster/datastore/aniketag/allData/syntheticData/train/delMe/noised/", f"{writeImgName}_{i}.png"))
                            """
                    """
                    
                    for imageNo,ema_sampled_images1 in enumerate(allImages):# allImages[-1:]
                        
                    
                        #take images into batch one by one
                    
                        
                        gt = []
                        
                        
                        for tempIndx,tempImage in enumerate(ema_sampled_images1):
                            
                            #writeImgName = f"{image_name[tempIndx]}_{wordLabel[tempIndx]}_{i}__{epoch}_{str(imageNo)}_{t[tempIndx]}.png" # last 0 is for non random noise based generation, noise is image generated from forward process

                            writerID = str(s_id[tempIndx].item())
                            txt = wordLabel[tempIndx]
                            imgNameWrite = image_name[tempIndx] 
                            imgNameWrite = imgNameWrite.split(".png")[0]
                            imgNameWrite = imgNameWrite+"_11_"+writerID 
                            
                            writeImgName = f"{imgNameWrite}_{txt}.png" # last 0 is for non random noise based generation, noise is image generated from forward process

                            
                            #print("\n\t writeImgName:",writeImgName," .shape",tempImage.shape," tempIndx:",tempIndx," writing:",os.path.join(dumpPath, writeImgName))
                            gt.append([dumpPath+writeImgName,wordLabel[tempIndx]])
                            
                            if args.dumpOrg == 1:
                                orgImg = imgs[tempIndx]
                                save_imagesOrg(orgImg,writeImgName,args)

                            else:
                                orgImg = None
                                
                            sampled_ema = save_images(writerDumpPath,orgImg,tempImage, os.path.join(writerDumpPath+"/new/", writeImgName),args, writeImgName)
                    """
                #exit()

                         
                # scp -r -P 60441 aniket@dnat.simula.no:/global/D1/projects/ZeroShot_Word_Recognition/E2E/allData/WordStylist/authorsModel .
                
                """
                # Iterate through each tensor in the batch and save as an image
                for i in range(mask_image.shape[0]):
                    img_array = mask_image[i].permute(1, 2, 0).numpy()  # Change shape from [3, 64, 256] to [64, 256, 3]
                    img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min())  # Normalize to [0, 1]
                    img_array = (img_array * 255).astype(np.uint8)  # Convert to [0, 255] and then to uint8
                    
                    img = Image.fromarray(img_array)
                    img.save(os.path.join("/cluster/datastore/aniketag/allData/syntheticData/train/delMe/noised/", f"mask_image_{i}.png"))

                    #print(f"Saved mask_image_{i}.png with shape: {img_array.shape} and type: {type(img)}")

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
            
                logger.info("\n\t correctCount: %d \t totCount: %d \t accuracy: %.2f \t tot accepted: %d \t delCount: %d \t tot images: %d",correctCount, totCount, (correctCount * 1.0 / totCount), len(os.listdir(writerDumpPath)), delCount, len(os.listdir(writerDumpPath)))
            #exit()   
            #input("check!!!")
            # Create a dictionary to store layer-wise weight averages
            weight_averages = {}
    
            
            #print("\n\t time taken by batch:",epoch,"\t : ",print_time(time.time()-tick)," \t batch number:",i," correctCount:",correctCount)   
            
        print("\n\t time taken by epoch:",epoch,"\t : ",print_time(time.time()-tick))   
        


import warnings
warnings.filterwarnings("ignore")

#from htr.utils import word_dataset,iam_dataset
#from htr.utils.iam_dataset import *
#from htr.utils import config
from htr.models import HTRNet
from htr.utils.config import head_type,cnn_cfg,head_cfg,flattening,stn,fixed_size

#from htr.htrInference import *
from  ResPhoSCNetZSL.modules.datasets import phosc_dataset
import pickle

"""
    check authorBasePath,phosc,phosc,allInOneIndx (No of characters)
    gtPath,savePath, sidChange,fullSampling,trascriptionPlusOCR
"""
def main():
    '''Main function'''
    
    parser = argparse.ArgumentParser()
    #parser.add_argument('--epochs', type=int, default=657)
    
    parser.add_argument('--epochs', type=int, default=1)

    parser.add_argument('--batch_size', type=int, default=32)# batchSize
    parser.add_argument('--num_workers', type=int, default=8) 
    parser.add_argument('--img_size', type=int, default=(64, 256))  

    parser.add_argument('--gtPath', type=str, default=gtPath) #'./gt/gan.iam.tr_va.gt.filter27'
    #UNET parameters
    parser.add_argument('--channels', type=int, default=4, help='if latent is True channels should be 4, else 3')  
    parser.add_argument('--emb_dim', type=int, default=320)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_res_blocks', type=int, default=1)
    parser.add_argument('--save_path', type=str, default=savePath) # './wordStyleOutPut_600_preprocess_0/'
    

    parser.add_argument('--wandb_log', type=bool, default=False)
    parser.add_argument('--latent', type=bool, default=True)
    parser.add_argument('--img_feat', type=bool, default=True)
    parser.add_argument('--interpolation', type=bool, default=False)
    parser.add_argument('--writer_dict', type=str, default='./writers_dict.json')
    #parser.add_argument('--stable_dif_path', type=str, default=stableDiffPath, help='path to stable diffusion')
    
    parser.add_argument('--stable_dif_path', type=str, default="/cluster/datastore/aniketag/allData/supportingSoftwares/stableDiffusion/", help='path to stable diffusion')

    parser.add_argument('--loadPrev', type=int, default=1)
    parser.add_argument('--ddp', type=int, default=0)

    parser.add_argument('--ocr', type=int, default=1, help='perform OCR of the image!!!')   # savedOcrImages
    parser.add_argument('--savedOcrImages',  type=int, default=1)
    parser.add_argument('--partialLoad',  type=int, default=0)
    parser.add_argument('--saveLogs',  type=int, default=0)
    parser.add_argument('--torch', type=int, default=1)
    parser.add_argument('--parallel', type=int, default=0) 
    parser.add_argument('--partialCTC', type=int, default=0, help='use CTC loss only 10 percent of time')
    parser.add_argument('--fullSampling', type=int, default=1, help='call model every time')
    parser.add_argument('--loadPrevPath', type=str, default="/cluster/datastore/aniketag/allData/Htr/model/nor/norwegian9000_train_0_22sep/temp.pt")


    """
    parser.add_argument('--gt_train', type=str, default=gt_train) #  

    parser.add_argument('--csvRead', type=str, 
                        default=csvRead, 
                        help='training info from .csv instead of authors file') 
    """
    parser.add_argument('--authorBasePath', type=str, default= authorBasePath) # './wordStyleOutPut_600_preprocess_0/'

    parser.add_argument('--trascriptionPlusOCR', type=int, default=0,
                        help = "it joins transcription and OCR prediction as a conditional input")
    parser.add_argument('--phosc', type=int, default=0)
    parser.add_argument('--phos', type=int, default=0)
    parser.add_argument('--sidChange', type=int, default=0,help = "this modifies the writer while generating data")
    
    #parser.add_argument('--dataset', type=str, default='iam', help='iam or other dataset') 
    parser.add_argument('--dataset', type=str, default='norwegian', help='iam or other dataset') 
    parser.add_argument('--iam_path', type=str, default=dst_dir, help='path to iam dataset (images 64x256)')
    parser.add_argument('--device', type=str, default=device) 
    parser.add_argument('--device1', type=str, default=device1) 

    parser.add_argument('--lang', type=str, default= lang,help = "language") 
    parser.add_argument('--imgConditioned', type=int, default=1)
    parser.add_argument('--dumpOrg', type=int, default=1)
    parser.add_argument('--vaeFromDict', type=int, default=0)
    parser.add_argument('--maskCreation', type=int, default=1)
    parser.add_argument('--charImages', type=int, default=0)
    parser.add_argument('--wrdChrWrStyl', type=int, default=0)
    parser.add_argument('--attentionMaps', type=int, default=0,help= "return attention maps")
    parser.add_argument('--ocrTraining', type=int, default=0) 
    parser.add_argument('--boxLoss', type=int, default=0) 
    parser.add_argument('--textEmb', type=int, default=0) 
    parser.add_argument('--noiseEmb', type=int, default=0) 
    parser.add_argument('--charLevelEmb', type=int, default=0,help = "the word level embeddings are calculated by concatenating char level embeddings")
    
    n_gpus = torch.cuda.device_count()
    #assert n_gpus >= 2, f"Requires at least 2 GPUs to run, but got {n_gpus}"
    world_size = n_gpus
    
    #print("\n\t no of gpu:",world_size)
    
    args = parser.parse_args()
    if args.wandb_log==True:
        runs = wandb.init(project='DIFFUSION_IAM', name=f'{args.save_path}', config=args)

        wandb.config.update(args)

    #print("\n\t args:",args)
    
    print("\n Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")    

    print("\n")

    print("\n\t is model:",os.path.isfile(args.authorBasePath+ckptModelName))
    print("\n\t is model2:",os.path.isfile(args.authorBasePath+emaModelName))

    print("\n\t is model:",args.authorBasePath+ckptModelName)
    print("\n\t is model2:",args.authorBasePath+emaModelName)
    print("\n\t loadPrevPath:",args.loadPrevPath)


    #exit()


    assert args.phosc != 1 or MAX_CHARS == 10 or MAX_CHARS == 25, "MAX_CHARS should be 10 when args.phosc is 1"
    assert args.phos != 1 or MAX_CHARS == 10 or MAX_CHARS == 25, "MAX_CHARS should be 10 when args.phos is 1"

    
    #create save directories
    #setup_logging(args)
    
    if args.lang == "ENG":
        net = HTRNet(cnn_cfg, head_cfg,54, head=head_type, flattening=flattening, stn=stn)
    elif args.lang == "NOR":
        net = HTRNet(cnn_cfg, head_cfg,54, head=head_type, flattening=flattening, stn=stn)
    
    
        
    if args.ddp==1:
        net = torch.nn.DataParallel(net).to(args.device)


    ocrModel = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/model/temp_AllData.pt"

    if 1:#os.path.isfile(args.loadPrevPath):
        
        #net.load_state_dict(torch.load(args.loadPrevPath),strict= False)

        net.load_state_dict(torch.load(ocrModel),strict= True)

        print("\n\t Loading OCR model complete from path:",ocrModel)    
        
        """
        device = "cuda:1"
        device1 = 1

        """
        
        #print("\n\t is cuda:",torch.cuda.is_available())
        
        net.to(args.device)
        
        #print("\n\t net:",net)
        

    print('character vocabulary size', vocab_size)
    
    if 1:#args.dataset == 'iam' and args.dataset == 'norwegian':
        class_dict = {}
        for i, j in enumerate(os.listdir(f'{args.iam_path}')):
            class_dict[j] = i

        transforms = torchvision.transforms.Compose([
                        torchvision.transforms.ToTensor(),
                        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                            ])

            
    train_loader,style_classes,wr_dict,full_dict,image_wr_dict,img_word_dict = createDataLoader(args,transforms)
    
    #print("\n\t len train_loader:",len(train_loader)*args.batch_size)
    
    #print(full_dict)
    
    #input("check!!!")
    if args.ddp==1:
        unet = UNetModel(image_size = args.img_size, in_channels=args.channels, model_channels=args.emb_dim, out_channels=args.channels, num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes, context_dim=args.emb_dim, vocab_size=vocab_size, args=args, max_seq_len=OUTPUT_MAX_LEN)    
        unet = torch.nn.DataParallel(unet).to(args.device)
    else:    
        
        if args.phosc == 1 or args.phos == 1:
            
            #input("check!!")
            unet = UNetModelPhosc(image_size = args.img_size, in_channels=args.channels,
                            model_channels=args.emb_dim, out_channels=args.channels,
                            num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                            channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes,
                            context_dim=args.emb_dim, vocab_size=vocab_size, 
                            args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device) 
            
            
        else:
            print("\n\t Using Unet from wordstylist model!!!")
            
            
            if 0:#args.attentionMaps:
                
                #UNetModelAttention
                
                print("\n\t working on UNET with attention!!!")
                unet = UNetModelAttention(image_size = args.img_size, in_channels=args.channels,
                                model_channels=args.emb_dim, out_channels=args.channels,
                                num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                                channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes,
                                context_dim=args.emb_dim, vocab_size=vocab_size, 
                                args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device)    
            
                
            elif args.charLevelEmb:
                from unet import UNetModel  
                
                print("\n\t loading char level unet")
                unet = UNetModel(image_size = args.img_size, in_channels=args.channels,
                                model_channels=args.emb_dim, out_channels=args.channels,
                                num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                                channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes,
                                context_dim=args.emb_dim, vocab_size=vocab_size, 
                                args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device)    
            else:
                print("\n\t 11")
                
                from unet4 import UNetModel
                
                unet = UNetModel(image_size = args.img_size, in_channels=args.channels,
                                model_channels=args.emb_dim, out_channels=args.channels,
                                num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), 
                                channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes,
                                context_dim=args.emb_dim, vocab_size=vocab_size, 
                                args=args, max_seq_len=OUTPUT_MAX_LEN).to(args.device)    
                
            
                
            #input("check!!")
    
            #print("\n\t unet:\n",unet)
    
    #unet = torch.load("./wordStyleOutPut/models/ema_ckpt.pt")
    """    
    if args.loadPrev == 1 and os.path.isfile("./wordStyleOutPut/models/ckpt.pt"):
        unet.load_state_dict(torch.load("./wordStyleOutPut/models/ckpt.pt"))
        print("\n\t unet model loaded!!!")
    """
    # authorBasePath
    
    """
    if args.loadPrev == 1 and os.path.isfile("./regeneratedImages/models/ckpt4.pt"):
        unet.load_state_dict(torch.load("./regeneratedImages/models/ckpt4.pt"))
        print("\n\t unet model loaded!!!")
    """
    
    
    if args.loadPrev == 1 and os.path.isfile(args.authorBasePath+ckptModelName):
        
        print("\n\t device:",device," args.device:",args.device," \t model:",args.authorBasePath+ckptModelName)

        state_dict = torch.load(args.authorBasePath+ckptModelName,map_location=device)
        
        first_five_keys = list(state_dict.keys())#[:5]
        
        #print(f"State dict keys: {first_five_keys}")

        #print("\n\t state_dict keys:",first_five_keys," \n")
        
        #print("\n\t model summary")        
        #print(unet)
        model_keys = unet.state_dict().keys()
        #print(f"Model keys: {list(model_keys)}")  # Print first and last 5 keys for brevity

        # Print loaded keys
        
        #print("\n")
        unet.load_state_dict(state_dict,strict=False)
        print("\n\t 1.loaded:",args.authorBasePath+ckptModelName," \n")

    #import os

    #print("unet loading complete!!!",os.getcwd())

    optimizer = optim.AdamW(unet.parameters(), lr=0.0001)

    #optimizer = optimizer.load_state_dict(torch.load("./regeneratedImages/models/optim4.pt"))
    #optimizer = optimizer.load_state_dict(torch.load("./wordStyleOutPut/models/optim.pt"))

    mse_loss = nn.MSELoss()
    diffusion = Diffusion(img_size=args.img_size, args=args)
    
    ema = EMA(0.995)
    
    if args.boxLoss:
        ema_model = copy.deepcopy(unet).eval().requires_grad_(True)
    else:
        ema_model = copy.deepcopy(unet).eval().requires_grad_(False)
        
    
    if args.ddp==1:
        ema_model = torch.nn.DataParallel(ema_model).to(args.device)
    
    """    
    if args.loadPrev == 1 and os.path.isfile("./wordStyleOutPut/models/ema_ckpt.pt"):
        ema_model.load_state_dict(torch.load("./wordStyleOutPut/models/ema_ckpt.pt"))
        print("\n\t ema model loaded!!!")
    """
    """
    if args.loadPrev == 1 and os.path.isfile("./regeneratedImages/models/ema_ckpt4.pt"):
        ema_model.load_state_dict(torch.load("./regeneratedImages/models/ema_ckpt4.pt"))
        print("\n\t ema model loaded!!!")
    """
    if 0 :#args.loadPrev == 1 and os.path.isfile(args.authorBasePath+emaModelName):

        print("\n\t trying to loaded from:",args.authorBasePath+emaModelName)

        ema_model.load_state_dict(torch.load(args.authorBasePath+emaModelName,map_location=device),strict=False)
        print("\n\t ema model loaded from ",args.authorBasePath+emaModelName)


        ema_model1 = copy.deepcopy(unet).eval().requires_grad_(False)
        ema_model1 = None
        
        if args.ddp==1:
            ema_model1 = torch.nn.DataParallel(ema_model1).to(args.device)

    """    
    if args.loadPrev == 1 and os.path.isfile("./wordStyleOutPut/models/ema_ckpt.pt"):
        ema_model1.load_state_dict(torch.load("./wordStyleOutPut/models/ema_ckpt.pt"))
        print("\n\t ema model loaded!!!")
    """
    """
    if args.loadPrev == 1 and os.path.isfile("./regeneratedImages/models/ema_ckpt4.pt"):
        ema_model1.load_state_dict(torch.load("./regeneratedImages/models/ema_ckpt4.pt"))
        print("\n\t ema model loaded!!!")
    """
    
    if 0:#args.loadPrev == 1 and os.path.isfile(args.authorBasePath+emaModelName):
        ema_model1.load_state_dict(torch.load(args.authorBasePath+emaModelName,map_location=device),strict=False)
        print("\n\t ema1 model loaded!!!")
    else:
        ema_model1 = None
    
    #input("check!!!")
    
    
    if args.latent==True:
        print('Latent is true - Working on latent space')
        vae = AutoencoderKL.from_pretrained(args.stable_dif_path, subfolder="vae")
        
        if args.ddp==1:
            vae = torch.nn.DataParallel(vae).to(args.device)
        else:
            vae = vae.to(args.device)
        # Freeze vae and text_encoder
        vae.requires_grad_(False)
    else:
        print('Latent is false - Working on pixel space')
        vae = None

    train(diffusion, unet,net, ema, ema_model, ema_model1,vae, optimizer, mse_loss, train_loader, style_classes, vocab_size, transforms, args)


if __name__ == "__main__":
    main()
  
  
