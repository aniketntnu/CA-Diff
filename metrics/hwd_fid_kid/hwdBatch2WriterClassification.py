"""
    aim is it use the HWD for writer classification
"""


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

basePath2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/writerClassifications/"

org = "original"
syn = "noChange"


fakes = FolderDataset(
    basePath2, 
    filter_folder=syn  # Directly filter for swapWriter folders
)

logger.info(f"Number of images in fakes: {len(fakes.imgs)}")
print(f"Number of images in fakes: {len(fakes.imgs)}")


reals = FolderDataset(
    basePath2 , 
    filter_folder=org  # Directly filter for allCrops_preprocess folders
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
#fakes.imgs = aligned_fakes
#reals.imgs = aligned_reals

# Validate alignment
print("\n\t len(fakes.imgs) =",len(fakes.imgs))
logger.info(f"len(fakes.imgs) = {len(fakes.imgs)}") 
#assert len(fakes.imgs) == len(reals.imgs), "Mismatch in aligned dataset sizes."

# Calculate HWD scores
hwd = HWDScore(height=64).to("cuda:1")
score, allDistances = hwd(fakes, reals, stream=False)

# Create DataFrame with results
import pandas as pd
import os

if 0:
    df = pd.DataFrame({
        "Real Image Name": [os.path.basename(str(path)) for path in reals.imgs],
        "Fake Image Name": [os.path.basename(str(path)) for path in fakes.imgs],
        "Distance": [dist.item() for dist in allDistances]
    })

    # Save results to CSV
    #df.to_csv("image_distanc_swap_charIndex2.csv", index=False)
    #print(df)

    df["Sort Key"] = df["Real Image Name"].apply(lambda x: x.split("_")[0])

    # Sort by extracted key
    df = df.sort_values(by=["Sort Key", "Distance"], ascending=[True, False]).drop(columns=["Sort Key"])  # Remove temporary column

import pandas as pd
import os

# Example DataFrame
df = pd.DataFrame({
    "Real Image Name": [os.path.basename(str(path)) for path in reals.imgs],
    "Fake Image Name": [os.path.basename(str(path)) for path in fakes.imgs],
    "Distance": [dist.item() for dist in allDistances]
})

# Extract the base image name (part before the first underscore)
df["Base Image"] = df["Real Image Name"].apply(lambda x: x.split("_")[0])

# Find the row with the minimum distance for each base image group
min_distance_names = df.loc[df.groupby("Base Image")["Distance"].idxmin(), ["Base Image", "Real Image Name"]]

# Create a dictionary mapping Base Image -> Minimum Distance Real Image Name
min_image_name_mapping = dict(zip(min_distance_names["Base Image"], min_distance_names["Real Image Name"]))

# Add a new column with the minimum distance image name for each group
df["Min Distance Image Name"] = df["Base Image"].map(min_image_name_mapping)

# Drop the temporary column (optional)
df = df.drop(columns=["Base Image"])

# Save the DataFrame to a CSV file
file_path = "Image_Data_with_Minimum_Distance_Names.csv"
df.to_csv(file_path, index=False)

print(f"Data saved to: {file_path}")
print("Saved to image:",file_path)

# Save or display the updated DataFrame
import ace_tools as tools
tools.display_dataframe_to_user(name="Image Data with Minimum Distance Names", dataframe=df)
