    
#gtPath = "/cluster/datastore/aniketag/newHTR/HTR-best-practices/pytorch-fid/pytorch-fid/dataFiles/cvlTextPhosc2_icpr.txt"

gtFileName = "diffPen.txt"
gtPath = "/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt/diffPen.txt"

with open(gtPath, 'r') as f:
    train_data = f.readlines()
    train_data = [i.strip().split(' ') for i in train_data]
    wr_dict = {}
    full_dict = {}
    image_wr_dict = {}
    img_word_dict = {}
    wr_index = 0
    idx = 0

    minSid,maxSid = 10000,0
    

    skippedImages = 0
    presentImage = 0
    
    for indx,i in enumerate(train_data):
        
        if 0:#args.partialLoad:
            if indx == breakIndex:
                break
            
        s_id = i[0].split(',')[0]
        image = i[0].split(',')[1] + '.png'
        
        sid = int(s_id)
        
        if sid<minSid:
            minSid = sid
        
        if sid>maxSid:
            maxSid = sid

        
        # print("\n\t image =",image)
        #print("\n\t 1.:"," len:",len(allowedCrops.keys()))
        
        #fullImgPath = folderPath+image+'.png'
        
        
        if  0:#not image in allowedCrops.keys(): # and len(allowedCrops.keys()):
            skippedImages = skippedImages+1
            continue
        
        """
        if indx<5:
            print("\n\t indx:",indx," ",args.folderPath+image)
        """
        if 0:#os.path.isfile(args.folderPath+image):
            presentImage+=1
            
        transcription = i[1]
        #print(s_id)
        full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
        image_wr_dict[image] = s_id
        img_word_dict[image] = transcription
        idx += 1
        if s_id not in wr_dict.keys():
            wr_dict[s_id] = wr_index
            wr_index += 1
        
        
    #print('number of train writer styles', len(wr_dict)," \t indx:",indx)
    
    style_classes= len(wr_dict)
    

print("\n\t style_classes:",style_classes)
print("\n\t maxSid:",maxSid," minSid:",minSid)

#print("\n\t full_dict:",full_dict)'

with open("./data/diffPen.csv","w") as f:
    
    for idx in range(len(full_dict)):
        
        row = full_dict[idx]
        f.write(row['s_id']+","+row['image']+"\n")
    