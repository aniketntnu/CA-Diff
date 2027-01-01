import os
import pickle

writerDictPath = "/cluster/datastore/aniketag/writerClassification/writer-identification/genFiles/writerClassificationEmbeddings.pkl"

with open(writerDictPath,"rb") as f:
    writerDict = pickle.load(f)



for indx,key in enumerate(writerDict.keys()):
    
    print("\n\t key:",key," len:",writerDict[key].shape)

print("\n\t no of keys:",len(writerDict.keys()))