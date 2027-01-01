import os


path1 = "/cluster/datastore/aniketag/allData/norwegian/allCrops_preprocess_norwegian/"
path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/norwegian/styCrossAttentionTrain10Head4/"

set1 = set(os.listdir(path1))
set2 = set(os.listdir(path2))

common1 = set(set1).intersection(set2)

print("len(common) =",len(common1))

common2 = set(set2).intersection(set1)

print("len(common) =",len(common2))

missing =set2 - set1

print("len(missing) =",len(missing))

