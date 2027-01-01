import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch import optim
import pickle
from config import *

import logging

logging.basicConfig(
    #format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    #datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('./logs/delMe2.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)
logger = logging.getLogger('wordStylistGenerationLogs')
logger.info('--- wordStylistGenerationLogs ---')


latentPath3 = "/cluster/datastore/aniketag/allData/wordStylist/oneDMData_3.pkl"

with open("/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/IAM64_train.txt", 'r') as f:
    train_data = f.readlines()
    train_data = [i.strip().split(' ') for i in train_data]
    wr_dict = {}
    full_dict = {}
    image_wr_dict = {}
    img_word_dict = {}
    wr_index = 0
    idx = 0
    for i in train_data:
        s_id = i[0].split(',')[0]
        image = i[0].split(',')[1] + '.png'
        transcription = i[1]
        #print(s_id)
        full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
        image_wr_dict[image] = s_id
        img_word_dict[image] = transcription
        idx += 1
        if s_id not in wr_dict.keys():
            wr_dict[s_id] = wr_index
            wr_index += 1

    print('number of train writer styles', len(wr_dict))
    style_classes=len(wr_dict)
    print("\n\t len:",len(full_dict.keys()))

# Code to read a file containing a dictionary and print its contents

import ast

def read_dict_from_file(filename):
    # Open the file and read the content
    with open(filename, 'r') as file:
        content = file.read().strip()
    
    # Convert the string representation of the list back to an actual list
    missing_keys = ast.literal_eval(content)
    return missing_keys

# Specify the file name
filename = '/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/missingKeys.txt'

# Read and print the dictionary contents from the file
missing_keys = read_dict_from_file(filename)
print("Missing Keys:", len(missing_keys))

# Find common images between image_wr_dict keys and missing_keys
common_images = set(image_wr_dict.keys()).intersection(missing_keys)

# Display the result
print("List of Common Images:", common_images)
print("Common Images:", len(common_images))


"""
print("\n\t reading oneDMData_3.pkl from the path:",latentPath3)
with open(latentPath3,"rb") as f:
    imageTesorDict2 = pickle.load(f)        

imageTesorkeys2 = list(imageTesorDict2.keys())

print("\n\t total # of keys:",len(imageTesorkeys2))

logger.info('total # of keys:%s',str(len(imageTesorkeys2)))

print("\n\t 1st key:",imageTesorDict2[imageTesorkeys2[0]].keys())

# 	 1st key: dict_keys(['original_image', 'image_vae', 'laplace', 'content', 'wid', 'text', 'transcr'])
"""