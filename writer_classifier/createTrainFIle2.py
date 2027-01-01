import os

index = 1
basicFileName = ["oneDmGenData.txt","oneDmGtAuthorSyntheticAll.txt","oneDmGtAll.txt"][index]
splitFIleName =basicFileName.split(".")[0]
filePath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/"

with open(filePath+basicFileName,"r") as f:
    allLines = f.readlines()
    
    print("\n\t len(allLines):",len(allLines))
    
    with open(f"./data/{splitFIleName}.csv","w") as f:
        for indx,line in enumerate(allLines):
            print("\n\t indx:",indx," ",line)
            writerId= line.split(",")[0]
            
            imgName = line.split(" ")[0]
            imgName = imgName.split(",")[1]
            
            text = line.split(" ")[1]
            text = text.strip()
            f.write(writerId+","+imgName+"_"+text+" "+text+"\n")     
