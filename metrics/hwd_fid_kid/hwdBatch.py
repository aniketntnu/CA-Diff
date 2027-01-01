from pathlib import PosixPath
from hwd.datasets import FolderDataset
from hwd.scores import HWDScore
import pandas as pd

import string

import logging

logging.basicConfig(
    #format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    #datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('./logs/train.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)
logger = logging.getLogger('')
#logger = logging.getLogger('wordStylistGenerationLogs2')
#logger.info('--- wordStylistGenerationLogs2 ---')



def deriveBaseName(allImgs):
    
    d = dict()
    
    for imgName in allImgs:
        
        #imgName = str(imgName)
        basePath = str(imgName.parent) #imgName.split("/")[0:1] 

        imgName = imgName.name #imgName.split("/")[-1] 
        
        orgName = imgName.split("_")[0]
        
        if not orgName.endswith(".png"):
            d[orgName+".png"] = basePath+"/"+imgName
        else:
            d[orgName] = basePath+"/"+imgName
        
    return d

def align_datasets(realDict, fakeDict):
    # Find common base names
    common_base_names = set(realDict.keys()).intersection(set(fakeDict.keys()))
    
    # Sort common base names for consistent ordering
    sorted_base_names = sorted(common_base_names)
    
    print("\n\t common len(sorted_base_names) =",len(sorted_base_names))
    logger.info(f"common len(sorted_base_names) = {len(sorted_base_names)}")
    
    # Filter and align real and fake paths
    aligned_reals = [PosixPath(realDict[base_name]) for base_name in sorted_base_names]
    aligned_fakes = [PosixPath(fakeDict[base_name]) for base_name in sorted_base_names]
    
    logger.info(f"len(aligned_reals) = {len(aligned_reals)}")
    logger.info(f"len(aligned_fakes) = {len(aligned_fakes)}")
    return aligned_reals, aligned_fakes

# Paths to datasets
basePath1 = "./data/"
org = "1/"
syn = "2/"

#org = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
#syn = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/set1"

basePath1 = "/cluster/datastore/aniketag/allData/"
basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/z_wordStylist/"

org = "/wordStylist/"
syn = "/set3/"

# Create FolderDataset objects
#fakes = FolderDataset(basePath2 + syn)
#reals = FolderDataset(basePath1 + org)
fakeIndx = 4
fakeFolderLocation = ["charIndex_0","charIndex_1","charIndex_2","charIndex_3","noChange"][fakeIndx]


fakes = FolderDataset(
    basePath2 + syn, 
    filter_folder=fakeFolderLocation  # Directly filter for swapWriter folders
)

logger.info(f"Number of images in fakes: {len(fakes.imgs)}")
print(f"Number of images in fakes: {len(fakes.imgs)}")


if 1:
    reals = FolderDataset(
        basePath1 + org, 
        filter_folder="allCrops_preprocess"  # Directly filter for allCrops_preprocess folders
    )
    
if 0:
    reals = FolderDataset(
        basePath2 , 
        filter_folder="swapWriter"  # Directly filter for allCrops_preprocess folders
    )

    
logger.info(f"Number of images in reals: {len(reals.imgs)}")
print(f"Number of images in reals: {len(reals.imgs)}")

# Create dictionaries with base names
fakeDict = deriveBaseName(list(fakes.imgs))
realDict = deriveBaseName(list(reals.imgs))
"""
with open("./logs/fakeDict.txt","w") as f:
    
    for keys in fakeDict.keys():
        f.write(str(keys)+"\n")

with open("./logs/realDict.txt","w") as f:
    
    for keys in realDict.keys():
        f.write(str(keys)+"\n")
"""

print("\n\t len(fakeDict) =",len(fakeDict))
logger.info(f"len(fakeDict) = {len(fakeDict)}")
print("\n\t len(realDict) =",len(realDict))
logger.info(f"len(realDict) = {len(realDict)}")

# Align datasets based on common base names
aligned_reals, aligned_fakes = align_datasets(realDict, fakeDict)

# Update fakes and reals with aligned paths
fakes.imgs = aligned_fakes
reals.imgs = aligned_reals

# Validate alignment
print("\n\t len(fakes.imgs) =",len(fakes.imgs))
logger.info(f"len(fakes.imgs) = {len(fakes.imgs)}") 
assert len(fakes.imgs) == len(reals.imgs), "Mismatch in aligned dataset sizes."

# Calculate HWD scores
hwd = HWDScore(height=64).to("cuda:0")
score, allDistances = hwd(fakes, reals, stream=False)

# Create DataFrame with results
df = pd.DataFrame({
    "Real Image Path": [str(path) for path in reals.imgs],
    "Fake Image Path": [str(path) for path in fakes.imgs],
    "Distance": [dist.item() for dist in allDistances]
})

# Save results to CSV

#fileName = "image_distanc_swap_charIndex"+str(fakeIndx)+".csv"

if fakeIndx == 4:
    fileName = "image_distanc_charIndex"+str(fakeFolderLocation[fakeIndx])+".csv"
else:
    fileName = "image_distanc_charIndex"+str(fakeIndx)+".csv"

df.to_csv(fileName, index=False)

#df.to_csv("image_distanc_swap_charIndex1.csv", index=False)

print("Saved to image:",fileName)
#print(df)
