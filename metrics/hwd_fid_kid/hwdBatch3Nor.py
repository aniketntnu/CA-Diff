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
        
        if imgName.endswith(".jpg"):
            orgName = imgName.split(".jpg")[0]
        else:
            orgName = imgName.split(".png")[0]
        
        if not orgName.endswith(".jpg"):
            d[orgName+".jpg"] = basePath+"/"+imgName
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


#org = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
#syn = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/set1"

basePath1 = "/cluster/datastore/aniketag/allData/norwegian/"
#basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/"
#basePath2= "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/"

#basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM//"
# "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian/batch_wordStylist/"

#basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian/"   

basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/"  

#basePath2 = "/cluster/datastore/aniketag/allData/syntheticData//"
# /cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel

syn = "/norwegian/"#"backUp"#"/norwegian/"#"/diffusionPen/"

# Create FolderDataset objects
#fakes = FolderDataset(basePath2 + syn)
#reals = FolderDataset(basePath1 + org)
fakeIndx = 0
#fakeFolderLocation = ["charIndex_0","charIndex_1","charIndex_2","charIndex_3","noChange"][fakeIndx]

fakeFolderLocation = ["styCrossAttentionTrain10Head5","styCrossAttentionTrain10Head","batch13_","styCrossAttentionTrain10Head_old","styCrossAttentionTrain10Head2","styCrossAttentionTrain10Head3","batch_wordStylist","styCrossAttentionTrain10Head","oneDmSynthetic","styCrossAttentionTrain10HeadOneDmGt","styCrossAttentionTrain10HeadDiffPenGt_ckpt_diffPenGt","generatedData","wordStylistAuthorModel","styCrossAttentionTrain10Head"][fakeIndx]

logger.info(f"1.fakes = {basePath2 + syn}/{fakeFolderLocation}")

indxFolder = 0
compareWith = ["allCrops_preprocess_norwegian"][indxFolder]

if indxFolder == 0:
    fileName = "./paper1/image_distanc_styDiffNor_"+fakeFolderLocation+".csv"

print("\n\t fileName =",fileName)
logger.info(f"fileName = {fileName}")
print("\n\t 1.fakes =",basePath2 + syn+"/"+fakeFolderLocation)

if indxFolder == 0:
    print("\n\t 2.reals =",basePath1 + compareWith)
    logger.info(f"2.reals = {basePath1 + compareWith}")
else:
    print("\n\t 2.reals =",basePath2 + syn + compareWith)
    logger.info(f"2.reals = {basePath2 + syn + compareWith}")


fakes = FolderDataset(
    basePath2 + syn, 
    filter_folder=fakeFolderLocation  # Directly filter for swapWriter folders
)

logger.info(f"Number of images in fakes: {len(fakes.imgs)}")
print(f"Number of images in fakes: {len(fakes.imgs)}")

if indxFolder == 0:
    reals = FolderDataset(
        basePath1 , 
        filter_folder=compareWith  # Directly filter for allCrops_preprocess folders
    )
elif indxFolder == 1:
    reals = FolderDataset(
        basePath2 + syn, 
        filter_folder=compareWith  # Directly filter for swapWriter folders
    )

logger.info(f"Number of images in reals: {len(reals.imgs)}")
print(f"Number of images in reals: {len(reals.imgs)}")

# Create dictionaries with base names
fakeDict = deriveBaseName(list(fakes.imgs))
realDict = deriveBaseName(list(reals.imgs))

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
hwd = HWDScore(height=64).to("cuda:1")
score, allDistances = hwd(fakes, reals, stream=False)

# Create DataFrame with results
df = pd.DataFrame({
    "Real Image Path": [str(path) for path in reals.imgs],
    "Fake Image Path": [str(path) for path in fakes.imgs],
    "Distance": [dist.item() for dist in allDistances]
})

#fileName = "image_distanc_swap_charIndex"+str(fakeIndx)+"_"+str(setIndx)+".csv"
df.to_csv(fileName, index=False)

print("Saved to image:",fileName)
