import os
import torch

# write a code to read a dictionary from a file and check its keys and values
    
import os
import torch

def read_dict_from_file(file_path):
    if not os.path.exists(file_path):
        return None

    # Read the dictionary from the file
    dict_ = torch.load(file_path)
    
    # Check if the loaded object is a dictionary
    if not isinstance(dict_, dict):
        raise ValueError(f"The file at {file_path} does not contain a valid dictionary.")
    
    # Print up to 5 elements from the dictionary
    print("Preview of the dictionary (up to 5 elements):")
    for i, (key, value) in enumerate(dict_.items()):
        if i == 5:
            break
        print(f"{key}: {type(value)}")
    
    # Return the loaded dictionary
    return dict_

file_path = "/cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl"
#read_dict_from_file(file_path)

import pickle


def checkFile(file_path):
    with open(file_path,"rb") as f:
        imageTesorDict = pickle.load(f)

    #print("\n\t imageTesorDict.keys():",imageTesorDict.keys())
    print("\n\t imageTesorDict.keys():",len(imageTesorDict.keys()))
    #print("\n\t skipKeys:",skipKeys)
    print("\n\t process complete!!!")

    first_two_keys = list(imageTesorDict.keys())[:2]
    print("\n\t First Two Keys:", first_two_keys)

    # Iterate over the first two keys and print the required values and their shapes
    for key in first_two_keys:
        print(f"\n\t Processing key: {key}")
        tempDict = imageTesorDict[key]

        print("\n\t tempDict.keys():",tempDict.keys())
        
        if "images" in tempDict:
            print(f"\t images shape: {tempDict['images'].shape}")
        if "imageGlyph" in tempDict:
            print(f"\t imageGlyph: {tempDict['imageGlyph']}")
        if "wordEmbeddings" in tempDict:
            print(f"\t wordEmbeddings shape: {tempDict['wordEmbeddings'].shape}")
            print(f"\t text: {tempDict['text']}")

        if "writerId" in tempDict:
            print(f"\t writerId shape: {tempDict['writerId'].shape}")
        if "text" in tempDict:
            print(f"\t text: {tempDict['text']}")

    print("\n\t Process complete!!!")

#checkFile(file_path)

file_path = "/cluster/datastore/aniketag/allData/norwegian/cropWriterStyleEmbMobilenetV2Norwegian.pkl"

def checkFile1(file_path):
    with open(file_path,"rb") as f:
        imageTesorDict = pickle.load(f)

    #print("\n\t imageTesorDict.keys():",imageTesorDict.keys())
    print("\n\t imageTesorDict.keys():",len(imageTesorDict.keys()))
    #print("\n\t skipKeys:",skipKeys)
    print("\n\t process complete!!!")

    first_two_keys = list(imageTesorDict.keys())[:2]
    
    allKeys = list(imageTesorDict.keys())
    checkImage = "no-nb_digibok_2013060608065_0032_78"
    
    if checkImage in allKeys:
        print("\n\t present:", checkImage)
    else:
        print("\n\t absent:", checkImage)

    print("\n\t First Two Keys:", first_two_keys)
    # First Two Keys: ['no-nb_digibok_2013060608065_0017_38', 'no-nb_digibok_2013060608065_0028_103']
    # Iterate over the first two keys and print the required values and their shapes
    for key in first_two_keys:
        print(f"\n\t Processing key: {key}")
        tempDict = imageTesorDict[key]

        print("\n\t tempDict.keys():",tempDict.shape)

checkFile1(file_path)


"""
aniketag@hpc10:/$ ls /cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl -h
/cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl
aniketag@hpc10:/$ ls -l /cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl -h
-rw-rw-r-- 1 aniketag aniketag 34M Dec 23 18:11 /cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl
aniketag@hpc10:/$ screen -drr debug
[detached from 109134.debug]
aniketag@hpc10:/$ ls -l /cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pkl -h
-rw-rw-r-- 1 aniketag aniketag 40M Dec 23 18:13 /cluster/datastore/aniketag/allData/wordStylist/writerStyle/imageWord_norwegian_icdar2025.pk

"""