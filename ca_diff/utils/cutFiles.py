import os
import shutil

source_folder = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//ocrGen//"
dest_folder = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWriters/"

oovFile = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/outOfVocIAM.txt" 


with open(oovFile, 'r') as f:
    train_data = f.readlines()
    train_data = [i.strip().split(' ') for i in train_data]
    wr_dict = {}
    full_dict = {}
    image_wr_dict = {}
    img_word_dict = {}
    wr_index = 0
    idx = 0

    skippedImages = 0
    
    for indx,i in enumerate(train_data):
        
  
        s_id = i[0].split(',')[0]
        image = i[0].split(',')[1] #+ '.jpg'
        
        # print("\n\t image =",image)
        #print("\n\t 1.:"," len:",len(allowedCrops.keys()))
        
        
        transcription = i[1]
        #print(s_id)
        full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
        image_wr_dict[image] = s_id
        img_word_dict[transcription] = image
        idx += 1
        if s_id not in wr_dict.keys():
            wr_dict[s_id] = wr_index
            wr_index += 1



#print(img_word_dict)


totFiles = 0
skip = 0
# Recursively walk source folder 
for root, dirs, files in os.walk(source_folder):
  
  # Check for .png files
  for file in files:
    
    if file.endswith('.png'):
      
      transcription = file.split(".png")[0]
      transcription = transcription.split("_")[-1]
      
      if transcription in img_word_dict.keys():
        
        totFiles+=1
        # Construct source and destination file paths      
        source_path = os.path.join(root, file)  
        dest_path = os.path.join(dest_folder, file)  
        
        # Copy file to destination      
        #print(f"Copying {source_path} to {dest_path}")
        shutil.copy(source_path, dest_path)
        
        if totFiles%1000==0:
          print("\n\t totFiles:",totFiles," skip:",skip)
        
      else:
        skip+=1
        pass      
      
print("Copy completed!",totFiles)