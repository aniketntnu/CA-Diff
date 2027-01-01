import os

ocrImageNames = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/imageBaseName.txt"
oneDmPath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/IAM64_train.txt"
wordStylistPath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/styCrossTrn10HeadIcdar2025.txt"
ocr = dict()
one= dict()
word = dict()
commonImages = []
missedImages = []

if 0:
    with open(ocrImageNames,"r") as f:
        for line in f:
            splitLine = line.split(",")
            writerId = splitLine[0]
            imageName = splitLine[1].split(" ")[0]
            text = splitLine[1].split(" ")[1]
            
            #imageName = imageName.split("_")[0]
            
            ocr[imageName] = [writerId,text]


with open(oneDmPath,"r") as f:
    for line in f:
        splitLine = line.split(",")
        writerId = splitLine[0]
        imageName = splitLine[1].split(" ")[0]
        text = splitLine[1].split(" ")[1]
        
        #imageName = imageName.split("_")[0]
        
        one[imageName] = [writerId,text]

with open(wordStylistPath,"r") as f:
    for line in f:
        
        #print("==",line)
        splitLine = line.split(",")
        writerId = splitLine[0]
        imageName = splitLine[1].split(" ")[0]
        text = splitLine[1].split(" ")[1]
        
        imageName = imageName.split("_")[0]
        
        if imageName in one:
            
            commonImages.append(imageName)
            """
            if one[imageName][0] != writerId:
                print("\n\t writerId1:",one[imageName][0]," writerId2:",writerId," imageName:",imageName)
            """
        else:
            missedImages.append(imageName)
            #print("\n\t imageName not found:",imageName)    

        word[imageName] = [writerId,text]

print("\n\t commonImages:",len(commonImages)," missedImages:",len(missedImages))

newOneDmPath= "./data/oneDmGenData1.txt"

# Prepare a list of records grouped by writerId
records = []
for imageName in commonImages:
    writerId, text = one[imageName]
    records.append((writerId, imageName, text))

# Sort records by writerId
records.sort(key=lambda x: x[0])

# Write grouped records to a new file
with open(newOneDmPath, "w") as f:
    for writerId, imageName, text in records:
        f.write(f"{writerId},{imageName} {text}")

# Summary
print(f"\n\t commonImages: {len(commonImages)} missedImages: {len(missedImages)}")

#print("\n\t missed:",missedImages)
