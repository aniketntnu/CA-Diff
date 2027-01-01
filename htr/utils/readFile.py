

def readFile(filePath):
    
    gt = []
    #allFilterImages = os.listdir(self.basefolder)
    
    #print("\n\t allFilterImages =",len(allFilterImages))
    
    
    imageNames = dict()
    with open(filePath, 'r') as txt_file:
        for line in txt_file:
            
            parts = line.strip().split(',')
            
            #print("\n\t parts:",parts) # parts: ['0', 'f04-071-01-07.png_the the']
            
            if len(parts) == 2:  # Make sure the line has two parts
                writer_id = parts[0]
                image_info = parts[1].split(' ')
                image_info = image_info
                #print("\n\t writer_id =",writer_id ," image_info:",image_info)
                if len(image_info) == 2:  # Make sure the image info has two parts
                    image_name = image_info[0]
                    
                    image_name = image_name.split("_")[0]
                    
                    if 0:#subset == "train":
                        image_name = image_name[1:] 
                    
                    image_word = image_info[1]
                    
                    if 1:#image_name+".png" in allFilterImages:
                        imageNames[image_name+".png"] = image_word
                        gt.append((image_name, image_word))
                        
                    #print("\n\t image_name =",image_name,"\t image_word:",image_word," is file:",image_name+".png" in allFilterImages)
                    #print(os.path.isfile(self.basefolder+image_name+".png")," len(allFilterImages):",len(allFilterImages)," \t:",self.basefolder+image_name+".png")
                    #input("check!!")
                else:
                    
    #gt.append((img_path, transcr))
    return imageNames,gt               


imageNames,gt = readFile("/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/ckpt_diffPenGt.txt")

print("\n\t imageNames:",len(imageNames)," gt:",len(gt))
