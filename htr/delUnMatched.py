import os
import pandas as pd

imgBasePath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/"

folderIndx = 4

folderName = ["4head_1res_IamOfficialSplit_textPhos_onlyWordTrain_ShortSampling",
            "4head_1res_IamOfficialSplit_textPhos_onlyWordTrain",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus1",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus3",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus4"][folderIndx]

allImages = os.listdir(imgBasePath+folderName)

print("\n\t images before deletion:",len(allImages))

fileBasePath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allresults/testResults/"

allFiles = ["4head_1res_IamOfficialSplit_textPhos_onlyWordTrain_ShortSampling.csv",
            "4head_1res_IamOfficialSplit_textPhos_onlyWordTrain.csv",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus1.csv",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus3.csv",
            "4head_1res_IamOfficialSplit_textPhosSidOnePlus4.csv"]

dfFileName = allFiles[folderIndx]

df = pd.read_csv(fileBasePath+dfFileName)

print("\n\t image folder name:",folderName," dfFileName:",dfFileName," shape:",df.shape)
matchCount = 0
delCount = 0
delExpCount = 0
for indx,row in df.iterrows():

    try:    
        path = row["imgName"]
        
        text = path.split("__")[1]
        text = text.split("_")[1]
        text = text.split(".png")[0]
        
        #text = row["transcription"]
        #print("\n\t text:",text)
        
        """    
        if isinstance(text,float):
            
            try:
                os.remove(path)
            except Exception as e:
                print("\n\t path1:",path)
                print("\n\t text:",text)
                continue
        """
        
        
        text = text.replace(" ","")
        
        pred = row["prediction"]
        
        try:
            pred = pred.replace(" ","")
        except Exception as e:
            print("\n\t row1:",row)
            pass
        
        if text == pred:
            matchCount+=1
            continue
        else:
            try:
                os.remove(path)
                delCount+=1
            except Exception as e:
                delExpCount+=1
                #print("\n\t path2:",path)
                #print("\n\t e:",e)
                pass
    except Exception as e:
        #print("\n\t path =",path)
        #print("\n\t e:",e)
        pass
        
allImages = os.listdir(imgBasePath+folderName)

print("\n\t images after deletion:",len(allImages)," matchCount:",matchCount," delCount:",delCount," delExpCount:",delExpCount)
    
    
    




