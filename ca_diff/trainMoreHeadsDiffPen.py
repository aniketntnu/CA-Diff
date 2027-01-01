"""
    Main purpose is to train it on ONE-DM ground truth
    
    this script keeeps diff-pen option 1 and 
    increases no of heads
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision
from tqdm import tqdm
from torch import optim
import copy
import argparse
import json
import torch
from diffusers import AutoencoderKL
import wandb
import pickle
import random
from feature_extractor import ImageEncoder
from configDiffPen import *
os.environ["TRANSFORMERS_CACHE"] = "/cluster/datastore/aniketag/allData/pytrochWeights/"
os.environ["HF_HOME"] = "/cluster/datastore/aniketag/allData/pytrochWeights/"

import logging

logging.basicConfig(
    #format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    #datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('./logs/trainOneDmGT.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)
logger = logging.getLogger('')
#logger = logging.getLogger('wordStylistGenerationLogs2')
logger.info('--- wordStylistOneDmGT ---')


#MAX_CHARS = 
OUTPUT_MAX_LEN = MAX_CHARS #+ 2  # <GO>+groundtruth+<END>
#c_classes = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
#c_classes = '_Only thewigsofrcvdampbkuq.A-210xT5\'MDL,RYHJ"ISPWENj&BC93VGFKz();#:!7U64Q8?+*ZX/%'

c_classes = '_Only thewigsofrcvdampbkuq.A-210xT5\'MDL,RYHJ"ISPWENj&BC93VGFKz();#:!7U64Q8?+*ZX/%'

cdict = {c:i for i,c in enumerate(c_classes)}
icdict = {i:c for i,c in enumerate(c_classes)}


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
    return ll


def labelDictionary():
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
print('num_tokens', num_tokens)


print('num of character classes', char_classes)
vocab_size = char_classes + num_tokens


def save_images(images, path, args, **kwargs):
    grid = torchvision.utils.make_grid(images, **kwargs)
    if args.latent == True:
        im = torchvision.transforms.ToPILImage()(grid)
    else:
        ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
        im = Image.fromarray(ndarr)
    im.save(path)
    return im
import cv2




class IAMDataset(Dataset):
    def __init__(self, full_dict, image_path,writerImageDict, writer_dict, args, transforms=None,writerStyleDict =None):

        self.args = args
        self.data_dict = full_dict
        self.image_path = image_path
        self.writer_dict = writer_dict
    
        self.transforms = transforms
        self.output_max_len = OUTPUT_MAX_LEN
        self.max_len = MAX_CHARS
        self.writerImageDict = writerImageDict
        self.writerStyleDict = writerStyleDict
        if self.writerStyleDict is None:
            self.writerStyleDict = dict()
        else:
            self.writerStyleDict = writerStyleDict
            
        #self.writerStyleDict["writerID"] = [] # this decides for which wri
        
        #print("\n\t all keys:",self.writerImageDict.keys())
        
        self.n_samples_per_class = 16
        self.full_dict = full_dict
        self.indices = list(full_dict.keys())
        self.writerStyleImagePath = "/cluster/datastore/aniketag/allData/wordStylist/writerStyleImages.pkl"
        #print("\n\t self.indices =",self.indices)
        if not os.path.isfile(self.writerStyleImagePath):
            for idx in self.indices:
                new_style_images,style_paths = self.get_style_ref(self.data_dict[self.indices[idx]]['s_id'])
     
            with open(self.writerStyleImagePath, 'wb') as f:
                pickle.dump(self.writerStyleDict, f)
                print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
        else:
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
            
            ## writer classifier mobilenetv2 emb (320,16) # cropWriterStyleEmbMobilenetV22.pkl
            #with open("/cluster/datastore/aniketag/allData/wordStylist/cropWriterStyleEmbMobilenetV2.pkl", 'rb') as f:

            with open("/cluster/datastore/aniketag/allData/wordStylist/cropWriterStyleEmbMobilenetV22.pkl", 'rb') as f:

                self.writerStyleEmb = pickle.load(f)
                #print(f"writerStyleDict successfully saved to {self.writerStyleImagePath}")
                
                allKeys = list(self.writerStyleEmb.keys())
                print("\n\r records:",len(allKeys))
                
                """
                if 'a01-132x-07-02' in allKeys:
                    print("\n\t present")
                    logger.info("\n\t present")
                else:
                    #print("\n\t absent")
                    logger.info("\n\t absent")
                """
                
                
        self.latentPath1 = "/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3.pkl"
        self.latentPath2 ="/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3OnlyChar.pkl"
        self.vaeDictPath = "/cluster/datastore/aniketag/allData/wordStylist/oneDMDataFinal.pkl"
        
        if (self.args.vaeFromDict==1 and os.path.isfile(self.vaeDictPath)):
        
            print("\n\t reading  from the path:",self.vaeDictPath)
            with open(self.vaeDictPath,"rb") as f:
                self.imageTesorDict1 = pickle.load(f)        
                                
            self.imageTesorkeys1 = self.imageTesorDict1.keys()
            
            print("\n\t original word latent keys:",len(self.imageTesorkeys1))

        # /home/aniketag/Documents/phd/TensorFlow-2.x-YOLOv3_simula/Handwriting-1-master/PapersReimplementations/newWordStylist/font/FontDiffuser/src/modules/style_encoder.py
        if 1:

            if (self.args.vaeFromDict==1 and os.path.isfile(self.latentPath1)):
            
                print("\n\t reading imageWordLineVae3.pkl from the path:",self.latentPath1)
                with open(self.latentPath1,"rb") as f:
                    self.imageTesorDict3 = pickle.load(f)        
                                    
                self.imageTesorkeys1 = self.imageTesorDict1.keys()
                
                print("\n\t original word latent keys:",len(self.imageTesorkeys1))

            if (self.args.vaeFromDict==1 and os.path.isfile(self.latentPath2)):
            
                print("\n\t reading imageWordLineVae3.pkl from the path:",self.latentPath2)
                with open(self.latentPath2,"rb") as f:
                    self.imageTesorDict2 = pickle.load(f)        

                self.imageTesorkeys2 = self.imageTesorDict2.keys()

                print("\n\t original character latent keys:",len(self.imageTesorkeys2))
            
        #self.imageTesorDict1 = self.imageTesorDict1 | self.imageTesorDict2 | self.imageTesorDict3

        self.merged_dict = {}
        self.merged_dict.update(self.imageTesorDict1)
        self.merged_dict.update(self.imageTesorDict2)
        self.merged_dict.update(self.imageTesorDict3)

        self.imageTesorDict1 = self.merged_dict
        print("\n\t after merging:",len(self.imageTesorkeys1))

        
            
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
        
        if self.args.sameStyleCrop==1:
            style_paths[0] = styleCropName
            sameStyleCropEmb = [self.writerStyleEmb[imgName.split(".png")[0]] for imgName in style_paths][0]
            
            #logger.info(" sameStyleCropEmb:%s",sameStyleCropEmb.shape)
            
            sameStyleCropEmb = sameStyleCropEmb.requires_grad_(False)
            
        else:
            sameStyleCropEmb  = None 
            
        style_paths = [imgName.split(".png")[0] for imgName in style_paths]
        #logger.info("1.style_paths:%s",style_paths)
        
        #logger.info("1.style_paths:%s wr_id:%s styleCropName:%s",style_paths,wr_id,styleCropName)
        
        allStyleImages = torch.stack([self.writerStyleEmb[imgName] for imgName in style_paths])

        #print("\n\t len(allStyleImages) =",len(allStyleImages))
        
        with torch.no_grad():
            allStyImgAvg = torch.mean(allStyleImages,dim=0)
    
        #allStyImgAvg = allStyImgAvg.requires_grad_(False)
        
        if self.args.contextStyler:
            return style_paths,allStyleImages ,allStyImgAvg,sameStyleCropEmb
        else:
            return style_paths,allStyleImages ,allStyImgAvg
        

    def __getitem__(self, idx):
        
        #try:
        
        if 1:
            image_name = self.data_dict[self.indices[idx]]['image']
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
                #print("\n\t img_path:",img_path)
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
                
                #logger.info("\n\t 2.style_images:%s %s",new_style_images[0].shape,new_style_images[1].shape)
                
                #logger.info("\n\t 2.style_images: %s %s allStyImgAvg: %s", allStyleImages[0].shape, allStyleImages[1].shape, allStyImgAvg.shape)
                #logger.info("\n\t 2.word_embedding.shape: %s  wr_id: %s", len(word_embedding), wr_id.shape)
                #logger.info("\n\t 2.image_name: %s %s", image_name,label)
                                
                return image, word_embedding, wr_id,style_paths ,allStyleImages,allStyImgAvg
            
        """
        except Exception as e:
                logger.info("\n\t 3.style_images: %s %s allStyImgAvg: %s", allStyleImages[0].shape, allStyleImages[1].shape, allStyImgAvg.shape)
                logger.info("\n\t 3.word_embedding.shape: %s %s wr_id: %s", word_embedding[0].shape, word_embedding[1].shape, wr_id.shape)
                logger.info("\n\t 3.style_paths: %s", style_paths)
                print("\n\t error:",e)            
        """
        """
            copilot tell me how to handle the exception in __getitem__ in pytorch dataloader
            
        """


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



class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=(64, 128), args=None):
        self.noise_steps = 600 #noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.beta = self.prepare_noise_schedule().to(args.device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        self.img_size = img_size
        self.device = args.device

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))


    def sampling(self, model,new_style_images,allStyImgAvg,sameStyleCropEmb, vae, n, x_text, labels, args, mix_rate=None, cfg_scale=3):
        model.eval()
        tensor_list = []
        #if mix_rate is not None:
         #   print('mix rate', mix_rate)
        with torch.no_grad():
            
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

            try:
                style_images = new_style_images[0:x.shape[0],:,:,:]
            except Exception as e:
                style_images = None
                pass
            
            #print("\n\t style_images.shape:",style_images.shape)# 1.style.shape: torch.Size([3, 2, 64, 384])
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0, disable=True):

                t = (torch.ones(n) * i).long().to(self.device)
                
                if args.wordEmb:
                    #predicted_noise,hFlatten,context = model(x,allStyImgAvg[0:x.shape[0],:,:],new_style_images=None, timesteps=t, context=text_features, y=labels, or_images=None)
                    
                    predicted_noise,hFlatten,context = model(x,allStyImgAvg[0:x.shape[0],:,:],allStyleVect=sameStyleCropEmb,new_style_images=None, timesteps=t, context=text_features, y=labels)
                    #print("\n\t predicted_noise,hFlatten,context =",predicted_noise.shape,hFlatten.shape,context.shape)

                    #                                = model(x,styleAvg,style,style, timesteps ,context, y)

                    #predicted_noise,hFlatten,context= model(x,allStyImgAvg,allStyleVect=sameStyleCropEmb,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)

                elif args.contextStyler:
                    predicted_noise = model(x,allStyImgAvg[0:x.shape[0],:,:],allStyleVect=sameStyleCropEmb[0:x.shape[0],:,:],new_style_images=None, timesteps=t, context=text_features, y=labels, or_images=None)

                else:                
                    predicted_noise = model(x,allStyImgAvg[0:x.shape[0],:,:],style_images,None, t, text_features, labels, mix_rate=mix_rate)
                
                if 0:#cfg_scale > 0:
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
                    
                    

                def print_variable_info(var_dict):
                    """
                    Print detailed information about each variable in the given dictionary.
                    
                    Args:
                    var_dict (dict): A dictionary where keys are variable names (str) and values are the variables (tensors/arrays).
                    """
                    for var_name, var in var_dict.items():
                        if isinstance(var, torch.Tensor):
                            print(f"Variable '{var_name}':")
                            print(f"  Type: {type(var)}")
                            print(f"  Data Type: {var.dtype}")
                            print(f"  Shape: {var.shape}")
                            print(f"  Device: {var.device}")
                            print(f"  Requires Grad: {var.requires_grad}")
                            print(f"  Sample Values: {var.flatten()[:5]}")  # Print first 5 elements as a sample
                            print('-' * 40)
                        else:
                            print(f"Variable '{var_name}': Type: {type(var)} - Not a tensor or array.")
                            print('-' * 40)

                """
                print_variable_info({
                    'alpha': alpha,
                    'alpha_hat': alpha_hat,
                    'beta': beta,
                    'x': x
                })

                # Step 1: Compute 1 / sqrt(alpha)
                sqrt_alpha = torch.sqrt(alpha)
                inv_sqrt_alpha = 1 / sqrt_alpha

                # Step 2: Compute (1 - alpha) / sqrt(1 - alpha_hat)
                one_minus_alpha = 1 - alpha
                sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat)
                term1 = one_minus_alpha / sqrt_one_minus_alpha_hat

                print("\n\t term1",term1," predicted_noise.shape:",predicted_noise.shape)
                
                # Step 3: Compute the first part of the expression
                part3= term1 * predicted_noise
                part0= (x - part3)
                part1 = inv_sqrt_alpha * part0

                # Step 4: Compute sqrt(beta)
                sqrt_beta = torch.sqrt(beta)

                # Step 5: Compute the second part of the expression
                part2 = sqrt_beta * noise

                # Step 6: Compute the final expression
                x = part1 + part2
                """
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
                
        model.train()
        if args.latent==True:
            latents = 1 / 0.18215 * x
            image = vae.decode(latents).sample

            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()
    
            image = torch.from_numpy(image)
            x = image.permute(0, 3, 1, 2)
        else:
            x = (x.clamp(-1, 1) + 1) / 2
            x = (x * 255).type(torch.uint8)
        return x

def readFlags(args):
    
    with open(args.stopFlag,"r") as f:
        stopValue = int(f.readline())
    
    return stopValue


def clip_style_loss(hFlatten, context):
    # Normalize the embeddings along the channel dimension for cosine similarity
    hFlatten_normalized = F.normalize(hFlatten, dim=-1)
    context_normalized = F.normalize(context, dim=-1)

    # Compute cosine similarity between the normalized embeddings
    cosine_similarity = (hFlatten_normalized * context_normalized).sum(dim=-1)

    # Compute the loss as 1 - mean cosine similarity (to minimize distance)
    loss = 1 - cosine_similarity.mean()
    return loss
    
def train(diffusion, model, ema, ema_model, vae, optimizer, mse_loss, loader, num_classes, vocab_size, transforms, args):
    model.train()
    """
    try:
        with open(args.stopFlag,"r") as f:
            stopValue = int(f.readline())
        
    except Exception as e:
        print("\n\t stop flag issue:",e)            
    """
    
    stopValue = readFlags(args)

    if stopValue == 0:
        logger.info('Stopping Epoch stopValue:%s',stopValue)
        exit()
    
    import time
    print('Training started....')
    logger.info("Training started....")
    for epoch in range(args.epochs):
        
        stopValue = readFlags(args)

        if stopValue == 0:
            logger.info('Stopping Epoch stopValue:%s',stopValue)

            exit()
        
        
        pbar = tqdm(loader, disable=True)


        logger.info('Epoch:%s stopValue:%s',epoch,stopValue)

        print('Epoch:', epoch," stopValue:",stopValue)
        # new_style_images,
        start_time = time.time()

        #for i, (images, word, s_id,style_paths,allStyleImages,allStyImgAvg,sameStyleCropEmb) in enumerate(pbar): #,allStyleImages

        for i, (images, word, s_id,style_paths,allStyleImages,allStyImgAvg) in enumerate(pbar): #,allStyleImages
            
                    
            #print("\n\t i:",i)
            allStyImgAvg = allStyImgAvg.to(args.device)

            if args.sameStyleCrop==0:
                sameStyleCropEmb = None
                
            if args.sameStyleCrop==1:
                sameStyleCropEmb = sameStyleCropEmb.permute(0,2,1)
                sameStyleCropEmb = sameStyleCropEmb.to(args.device)
            
            stopValue = readFlags(args)
            
            if stopValue == 0:
                exit()
            
            images = images.to(args.device)
            #new_style_images = new_style_images.to(args.device)
            original_images = images
            text_features = word.to(args.device)
            s_id = s_id.to(args.device)
            
            #logger.info(" epoch:%s:",epoch)

            #print("\n\t images =",images.shape," text_features.shape:",text_features.shape," s_id.shape:",s_id.shape)
            # " new_style_images.shape:",new_style_images.shape,
            #print("\n\t style_paths:",len(style_paths))
            #print("\n\t style_paths:",len(style_paths[0])," styleImage.shape:",allStyleImages[0].shape," allStyImgAvg.shape:",allStyImgAvg.shape)
            #logger.info("images =%s new_style_images =%s original_images =%s text_features =%s",images.shape, new_style_images.shape, original_images.shape, text_features.shape)
            
            if args.latent == True and args.vaeFromDict !=1:
                images = vae.encode(images.to(torch.float32)).latent_dist.sample()
                images = images * 0.18215
                latents = images
            
            if args.vaeFromDict ==1:
                latents = images             
            
            t = diffusion.sample_timesteps(images.shape[0]).to(args.device)
            x_t, noise = diffusion.noise_images(images, t)
            
            if np.random.random() < 0.1:
                labels = None

            if args.wordEmb:
                predicted_noise,hFlatten,context = model(x_t,allStyImgAvg,allStyleVect=sameStyleCropEmb,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)

                #print("\n\t taining shape:",predicted_noise.shape,hFlatten.shape,context.shape)
                
            elif args.contextStyler:
                predicted_noise = model(x_t,allStyImgAvg,allStyleVect=sameStyleCropEmb,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)
                
            else:
                predicted_noise = model(x_t,allStyImgAvg,new_style_images=None, original_images=original_images, timesteps=t, context=text_features, y=s_id, or_images=None)
            
            #predicted_noise =model(x,allStyImgAvg[0:x.shape[0],:,:],style_images,None, t, text_features, labels, mix_rate=mix_rate)
            
            loss = mse_loss(noise, predicted_noise)
            
            # Compute the CLIP-style embedding distance loss
            if args.wordEmb:
                embedding_loss = clip_style_loss(hFlatten, context)
            else:
                embedding_loss = 0
            
            optimizer.zero_grad()
            
            if epoch>300:
                loss = loss + embedding_loss
            else:
                loss = loss + embedding_loss
                
            loss.backward()
            optimizer.step()
            ema.step_ema(ema_model, model)
            #pbar.set_postfix(MSE=loss.item())
            
            if args.wordEmb:
                logger.info("\n\t Total Loss =%f epoch:%d",loss.item(),epoch)
                print("\n\t Total Loss=",loss.item()," epoch:",epoch)
            else:
                
                if i==54:
                    logger.info("\n\t Total Loss =%f epoch:%d",loss.item(),epoch)
                    print("\n\t Total Loss=",loss.item()," epoch:",epoch)                
    
        if epoch % 10 == 0:
            # if args.img_feat is True:
            #     n=16
            #     labels = image_features
            # else:
            
        
            labels = torch.arange(16).long().to(args.device)
            n=len(labels)
                    
            words = ['text', 'getting', 'prop',"Lord","gazing","tonight","cosmic","happen","lurking","January","early","Heaven","matters"]
            for x_text in words: 
                
                stopValue = readFlags(args)
                
                if stopValue == 0:
                    break
                                
                logger.info('Epoch:%s stopValue:%s',epoch,stopValue)

                print('Epoch:', epoch," stopValue:",stopValue)
                
                new_style_images=None 
                ema_sampled_images = diffusion.sampling(ema_model,new_style_images,allStyImgAvg,sameStyleCropEmb, vae, n=n, x_text=x_text, labels=labels, args=args)
                sampled_ema = save_images(ema_sampled_images, os.path.join(args.save_path, 'images', f"{x_text}_{epoch}.jpg"), args)
                
                if args.wandb_log==True:
                    wandb_sampled_ema= wandb.Image(sampled_ema, caption=f"{x_text}_{epoch}")
                    wandb.log({f"Sampled images": wandb_sampled_ema})
                    
            print("\n\t saving model:",os.path.join(args.save_path,"models", args.saveModelName))
            torch.save(model.state_dict(), os.path.join(args.save_path,"models", args.saveModelName))
            torch.save(ema_model.state_dict(), os.path.join(args.save_path,"models",args.saveModelName))
            
            #torch.save(optimizer.state_dict(), os.path.join(args.save_path,"models", "optim.pt"))   


        end_time = time.time()
        elapsed_time = end_time - start_time

        # Convert to minutes and seconds
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)

        print(f"Elapsed time: {minutes} minutes and {seconds} seconds")




def main():
    '''Main function'''
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3000)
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
    parser.add_argument('--device', type=str, default='cuda:1') 
    parser.add_argument('--wandb_log', type=bool, default=False)
    parser.add_argument('--latent', type=bool, default=True)
    parser.add_argument('--img_feat', type=bool, default=True)
        
    parser.add_argument('--interpolation', type=bool, default=False)
    parser.add_argument('--writer_dict', type=str, default='./writers_dict.json') #
    parser.add_argument('--stable_dif_path', type=str, default="/cluster/datastore/aniketag/allData/supportingSoftwares/stableDiffusion/", help='path to stable diffusion')
    parser.add_argument('--iam_path', type=str, default='/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/', help='path to iam dataset (images 64x256)')

    # experiment wise changing parameter
    
    parser.add_argument('--gt_train', type=str, default=gt_train) #  
    
    #gtPth = "/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/delMe.txt"
    
    #parser.add_argument('--gt_train', type=str, default=gtPth) #  

    parser.add_argument('--loadPrev', type=int, default=0,help ="model from authorBasePath gets loaded")
    parser.add_argument('--save_path', type=str, default=save_path,help = "this is location where it savesthe new model" ) 
    #parser.add_argument('--saveModelName', type=str, default= saveModelName ,help = "by this name save model at save_path" ) 
    parser.add_argument('--saveModelName', type=str, default= saveModelName,help = "by this name save model at save_path" ) 

    #ema_ema_charImageNoWriter_2_qkvChange.pt
    
    parser.add_argument('--trascriptionPlusOCR', type=int, default=0,help = "it joins transcription and OCR prediction as a conditional input")

    parser.add_argument('--phosc', type=int, default=0)
    parser.add_argument('--phos', type=int, default=0)
    parser.add_argument('--authorBasePath', type=str, default= authorBasePath,help = "This is old model path") # './wordStyleOutPut_600_preprocess_0/'
    #parser.add_argument('--lang', type=str, default= ["eng","nor"][0],help = "language") 

    parser.add_argument('--stopFlag', type=str, default = "./flags/stopFlagsameStyleCrop1.txt",help ="flag to stop program") # partialLoad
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
    parser.add_argument('--contextStyler', type=int, default=0, help='apply cross Attention on context embeddings')
    parser.add_argument('--wordEmb', type=int, default=0, help='for word spotting') # 

    parser.add_argument('--batchCrossAttention', type=int, default=0, help='inject another image feature this # indicates self srength') # 
    parser.add_argument('--spatialCross', type=int, default=0, help='spatialLayoutChange') # 


    args = parser.parse_args()
    
    print("\n Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")    

    print("\n")

    args = parser.parse_args()
    if args.wandb_log==True:
        runs = wandb.init(project='DIFFUSION_IAM', name=f'{args.save_path}', config=args)

        wandb.config.update(args)
    
    #create save directories
    setup_logging(args)

    print('character vocabulary size', vocab_size)
    
    
    def readVAE(args):
        # Define paths for VAE dictionaries
        latentPath1 = "/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3.pkl"
        latentPath2 = "/cluster/datastore/aniketag/allData/wordStylist/imageWordLineVae3OnlyChar.pkl"
        vaeDictPath = "/cluster/datastore/aniketag/allData/wordStylist/oneDMDataFinal.pkl"

        # Initialize dictionaries
        imageTesorDict1 = {}
        imageTesorDict2 = {}
        imageTesorDict3 = {}

        # Check for vaeFromDict flag and load dictionaries
        if args.vaeFromDict == 1 and os.path.isfile(vaeDictPath):
            print("\n\t Reading from the path:", vaeDictPath)
            with open(vaeDictPath, "rb") as f:
                imageTesorDict1 = pickle.load(f)
            print("\n\t Original word latent keys:", len(imageTesorDict1.keys()))

        if args.vaeFromDict == 1 and os.path.isfile(latentPath1):
            print("\n\t Reading imageWordLineVae3.pkl from the path:", latentPath1)
            with open(latentPath1, "rb") as f:
                imageTesorDict3 = pickle.load(f)
            print("\n\t Original word latent keys in imageWordLineVae3.pkl:", len(imageTesorDict3.keys()))

        if args.vaeFromDict == 1 and os.path.isfile(latentPath2):
            print("\n\t Reading imageWordLineVae3OnlyChar.pkl from the path:", latentPath2)
            with open(latentPath2, "rb") as f:
                imageTesorDict2 = pickle.load(f)
            print("\n\t Original character latent keys in imageWordLineVae3OnlyChar.pkl:", len(imageTesorDict2.keys()))

        # Merge dictionaries
        merged_dict = {}
        merged_dict.update(imageTesorDict1)
        merged_dict.update(imageTesorDict2)
        merged_dict.update(imageTesorDict3)

        print("\n\t After merging, total keys:", len(merged_dict.keys()))
        print("11",list(merged_dict.keys())[:10])
        
        return list(merged_dict.keys())

        
        
    
    
    if args.dataset == 'iam':
        class_dict = {}
        for i, j in enumerate(os.listdir(f'{args.iam_path}')):
            class_dict[j] = i

        transforms = torchvision.transforms.Compose([
                        torchvision.transforms.ToTensor(),
                        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                            ])
        logger.info("\n\t opening file:%s",args.gt_train)
        
        merged_dict_keys = readVAE(args)
        
        present,absent = 0,0
        
        allAbsent = []
        with open(args.gt_train, 'r') as f:
            train_data = f.readlines()
            train_data = [i.strip().split(' ') for i in train_data]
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
                image = i[0].split(',')[1] + '.png'
                transcription = i[1]
                
                if image not in merged_dict_keys:
                    absent += 1
                    allAbsent.append(image)
                    continue
                else:
                    present += 1
                
                if len(transcription)==1 and not transcription.isalnum():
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
                        
            logger.info("maxWordLen:%s total record:%s",maxWordLen,i)
            print('number of train writer styles', len(wr_dict)," total records:",i),
            style_classes=len(wr_dict)

            print("\n\t present:",present," absent:",absent)
            print("\n\t allAbsent:",allAbsent)
    
        
        # create json object from dictionary if you want to save writer ids
        json_dict = json.dumps(wr_dict)
        f = open("writers_dict_train.json","w")
        f.write(json_dict)
        f.close()
        
        #print("\n\t writerImageDict:",writerImageDict)
        
        #logger.info("\n\t writerImageDict:%s",writerImageDict)
        
        """
        if args.vaeFromDict==1:
            styleDictCreation = IAMDataset(full_dict, args.iam_path,writerImageDict, wr_dict, args, transforms=transforms)

            styleDictCreation.createStyleDict()

            del styleDictCreation
        """
        train_ds = IAMDataset(full_dict, args.iam_path,writerImageDict, wr_dict, args, transforms=transforms)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    if not args.contextStyler and not args.wordEmb:
        print("\t using UNET2 architecture")

        from unet2 import UNetModel
    elif args.contextStyler:
        print("\t using UNET3 architecture")

        from unet3 import UNetModel
    elif args.wordEmb:
        print("\t using UNET4 architecture")
        from unet4 import UNetModel
        
    unet = UNetModel(args,image_size = args.img_size, in_channels=args.channels, model_channels=args.emb_dim, out_channels=args.channels, num_res_blocks=args.num_res_blocks, attention_resolutions=(1,1), channel_mult=(1, 1), num_heads=args.num_heads, num_classes=style_classes, context_dim=args.emb_dim, vocab_size=vocab_size,max_seq_len=OUTPUT_MAX_LEN).to(args.device)    
    
    if args.loadPrev == 1 and os.path.isfile(args.save_path+saveModelName): #and os.path.isfile(args.save_path+saveModelName):
        
        
        #loadPath = "/cluster/datastore/aniketag/allData/wordStylist/models/icdar2025/IAM/styCrossAttentionTrain10HeadOneDmGt//models/ckpt_oneDmGt.pt/models/ckpt_oneDmGt.pt"

        #unet.load_state_dict(torch.load(loadPath),strict=True)

        unet.load_state_dict(torch.load(args.save_path+saveModelName,map_location=args.device),strict=True)
        #unet.load_state_dict(torch.load(args.save_path+saveModelName,map_location=args.device),strict=False)
        #unet.load_state_dict(torch.load("/cluster/datastore/aniketag/allData/wordStylist/models/IAM/wordEmb/models/ckpt.pt",map_location=args.device),strict=True)
        print("\n\t unet model loaded from:",args.save_path+saveModelName," on:")

        device_unet = next(unet.parameters()).device
        print("\t unet model is currently on device:", device_unet)
    else:
        print("\n\t training fraom scratch!!!")

    optimizer = optim.AdamW(unet.parameters(), lr=0.0001)

    mse_loss = nn.MSELoss()
    diffusion = Diffusion(img_size=args.img_size, args=args)
    
    ema = EMA(0.995)
    ema_model = copy.deepcopy(unet).eval().requires_grad_(False)
    
    if args.latent==True:
        print('Latent is true - Working on latent space')
        vae = AutoencoderKL.from_pretrained(args.stable_dif_path, subfolder="vae")
        vae = vae.to(args.device)
        
        # Freeze vae and text_encoder
        vae.requires_grad_(False)
    else:
        print('Latent is false - Working on pixel space')
        vae = None

    train(diffusion, unet, ema, ema_model, vae, optimizer, mse_loss, train_loader, style_classes, vocab_size, transforms, args)


if __name__ == "__main__":
    main()
  
  
