import torch
import torchvision
import os
import pandas as pd
import pickle

def createDataLoader(args):
    
    class_dict = {}
    for i, j in enumerate(os.listdir(f'{args.iam_path}')):
        class_dict[j] = i

    transforms = torchvision.transforms.Compose([
                    torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                        ])


    if args.csvRead:
        df = pd.read_csv(args.csvRead)
        imgValues = set(df.imageName)
        
        with open("./gt/image_wr_dict.pkl", "rb") as pickle_file:
            imgWriteDict = pickle.load(pickle_file)


        keys = set(imgWriteDict.keys())

        imgValues = imgValues.intersection(keys)
    


    with open(args.gt_train, 'r') as f:
        train_data = f.readlines()
        #print("\n\t train_data:",train_data)
        
        if not args.csvRead:
            train_data = [i.strip().split(' ') for i in train_data]
            
        wr_dict = {}
        full_dict = {}
        image_wr_dict = {}
        img_word_dict = {}
        wr_index = 0
        idx = 0
        

        for rowNo,i in enumerate(train_data):
            
            #print("\n\t i:",i)
            
            try:
                s_id = i[0].split(',')[0]
                image = i[0].split(',')[1] 
                transcription = i[1]
            except Exception as e:
                
                """
                    this part will be active only when input is .csv 
                """
                
                if rowNo>=df.shape[0]:
                    break
                
                actualText = df.loc[rowNo,"Actual"]
                image = df.loc[rowNo,"imageName"]

                
                if args.trascriptionPlusOCR:
                    
                    transcription = df.loc[rowNo,"Predicted_All"]

                    if len(transcription)<32:
                        transcription = transcription.ljust(32)

                    if isinstance(actualText, float):
                        actualText = "None"

                    if len(actualText)<10:
                        actualText = actualText.ljust(10)

                    
                    try:
                        transcription = actualText+transcription
                    except Exception as e:
                        transcription = actualText+transcription
                    
                    #print("\n\t actualText df =",actualText)
                    #print("\n\t transcription df =",transcription)
                    #print("\n\t totallength:",len(transcription))
                
                else:

                    if isinstance(actualText, float):
                        actualText = "None"

                    if len(actualText)<10:
                        actualText = actualText.ljust(10)

                    transcription = actualText
                            
                #print("\n\t len transcription =",len(transcription))
            
                s_id = imgWriteDict[image]

            #print("\n\t sid dict:",s_id)
            
            #print(s_id)
            full_dict[idx] = {'image': image, 's_id': s_id, 'label':transcription}
            
            #print("\n\t full_dict[idx] =",full_dict[idx])

            
            #input("check11")

            
            image_wr_dict[image] = s_id
            img_word_dict[image] = transcription
            idx += 1
            if s_id not in wr_dict.keys():
                wr_dict[s_id] = wr_index
                wr_index += 1
    
        print('number of train writer styles', len(wr_dict))
        style_classes=len(wr_dict)
    
    # create json object from dictionary if you want to save writer ids
    
    """
    json_dict = json.dumps(wr_dict)
    f = open("writers_dict_train.json","w")
    f.write(json_dict)
    f.close()
    """
            
    #train_ds = IAMDataset(full_dict, args.iam_path, wr_dict, args, transforms=transforms)
    #train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    return full_dict,wr_dict,transforms
        