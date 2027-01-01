from hwd.datasets import FolderDataset
from hwd.datasets import FolderDataset
import pandas as pd
import os
os.environ["TORCH_HOME"] = "./weights"

#from datasets import FolderDataset
#from datasets import FolderDataset


#basePath  = "/media/aniketag/c4eb0693-4a65-4f0c-8d65-a6dad4b97ff9/hwdCompare/"
#org = "original"
#syn = "synthetic"


basePath1  = "./data/"
basePath2  = "./data1/"

org = "1/"
syn = "2/"
"""
fakes = FolderDataset(basePath1) # list(fakes)[6][0].size (256, 64)
reals = FolderDataset(basePath2) # list(reals)[6][0].size (256, 64)
"""

fakes = FolderDataset(basePath1+syn) # list(fakes)[6][0].size (256, 64)
#reals = FolderDataset(basePath1+syn) # list(fakes)[6][0].size (256, 64)

reals = FolderDataset(basePath1+org) # list(reals)[6][0].size (256, 64)

#fakes1 = fakes.unfold() 
#reals1 = reals.unfold()

print("\n\t fakes:",len(fakes)," reals:",len(reals))


from hwd.scores import HWDScore


hwd = HWDScore(height=64).to("cuda:0")
score,allDIstances = hwd(fakes,reals,stream=False)
print(f"HWD Score: {score} ,allDIstances:{allDIstances} average:{sum(allDIstances)/len(allDIstances)}")

real_image_paths = [str(path) for path in reals.imgs]
fake_image_paths = [str(path) for path in fakes.imgs]


# Extract image names (basename without directories)
real_image_names = [path.split("/")[-1] for path in real_image_paths]
fake_image_names = [path.split("/")[-1] for path in fake_image_paths]

# Convert distances to scalar values
distance_values = [dist.item() for dist in allDIstances]

# Create the DataFrame
df = pd.DataFrame({
    "Real Image Name": real_image_names,
    "Fake Image Name": fake_image_names,
    "Distance": distance_values
})

# Save to CSV or print
df.to_csv("./image_distances0.csv", index=False)
print("Saved to image_distances0.csv")
