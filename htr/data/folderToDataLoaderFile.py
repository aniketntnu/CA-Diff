
import os

path = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/styCrossAttentionTrain10Head/"

allFiles = os.listdir(path)

totFiles = len(allFiles)

print("\n\t names:",allFiles[:10])


with open("./data/styCrossTrn10HeadIcdar2025.txt","w") as f:
    for indx,nm in enumerate(allFiles):
        
        splitWord = nm.split("_")
    
        text = splitWord[-1].split(".png")[0] #nm.split("_")[0]
        
        #text= imageName.split("_")[1]
        
        #text = text.split(".png")[0]
        
        writerId = splitWord[1]
        
        #print("\n\t writerId =",writerId," text:",text," nm:",nm," ",nm.split("_"))
        
        nm = nm.split(".png")[0]
        f.write("\n"+writerId+","+nm+" "+text)
        
    
    
    
    
    







