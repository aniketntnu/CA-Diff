import numpy as np 
from skimage import io as img_io
from utils.word_dataset import WordLineDataset,WordLineDataset1
from utils.auxilary_functions import image_resize, centered
import os
import re
from utils.auxilary_functions import viewImage
import sys

class IAMDataset(WordLineDataset):
    def __init__(self, basefolder, subset, segmentation_level, fixed_size, transforms):
        super().__init__(basefolder, subset, segmentation_level, fixed_size, transforms)
        self.setname = 'IAM'
        self.trainset_file = '{}/{}/set_split/trainset.txt'.format(self.basefolder, self.setname)
        self.valset_file = '{}/{}/set_split/validationset1.txt'.format(self.basefolder, self.setname)
        self.testset_file = '{}/{}/set_split/testset.txt'.format(self.basefolder, self.setname)
        self.line_file = '{}/{}/ascii/lines.txt'.format(self.basefolder, self.setname)
        self.word_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/words.txt" #'{}/{}/ascii/words.txt'.format(self.basefolder, self.setname)
        self.word_path = '{}/{}/words'.format(self.basefolder, self.setname)
        self.line_path = '{}/{}/lines'.format(self.basefolder, self.setname)
        #self.stopwords_path = '{}/{}/iam-stopwords'.format(self.basefolder, self.setname)
        super().__finalize__()

    def main_loader(self, subset, segmentation_level) -> list:
        def gather_iam_info(self, set='train', level='word'):
            if subset == 'train':
                #valid_set = np.loadtxt(self.trainset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/train.uttlist', dtype=str)
                #print(valid_set)
            elif subset == 'val':
                #valid_set = np.loadtxt(self.valset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/validation.uttlist', dtype=str)
            elif subset == 'test':
                #valid_set = np.loadtxt(self.testset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/test.uttlist', dtype=str)
            else:
                raise ValueError
            if level == 'word':
                gtfile= self.word_file
                root_path = self.word_path
            elif level == 'line':
                gtfile = self.line_file
                root_path = self.line_path
            else:
                raise ValueError
            gt = []
            for line in open(gtfile):
                if not line.startswith("#"):
                    info = line.strip().split()
                    name = info[0]
                    name_parts = name.split('-')
                    pathlist = [root_path] + ['-'.join(name_parts[:i+1]) for i in range(len(name_parts))]
                    if level == 'word':
                        line_name = pathlist[-2]
                        del pathlist[-2]
                    elif level == 'line':
                        line_name = pathlist[-1]
                    form_name = '-'.join(line_name.split('-')[:-1])
                    #if (info[1] != 'ok') or (form_name not in valid_set):
                    if (form_name not in valid_set):
                        #print(line_name)
                        continue
                    img_path = '/'.join(pathlist)
                    transcr = ' '.join(info[8:])
                    if transcr.isalpha() and len(transcr)<=10:# and
                        gt.append((img_path, transcr))
                    
            print("\n\t 1.subset:",set," gt length:",len(gt)," original IAM:",gt[:5])     
                                
            return gt

        info = gather_iam_info(self, subset, segmentation_level)
        data = []
        for i, (img_path, transcr) in enumerate(info):
            if i % 1000 == 0:
                print('imgs: [{}/{} ({:.0f}%)]'.format(i, len(info), 100. * i / len(info)))
            #

            try:
                img = img_io.imread(img_path + '.png')
                img = 1 - img.astype(np.float32) / 255.0
                img = image_resize(img, height=img.shape[0] // 2)
            except:
                continue
                
            #except:
            #    print('Could not add image file {}.png'.format(img_path))
            #    continue

            # transform iam transcriptions
            transcr = transcr.replace(" ", "")
            # "We 'll" -> "We'll"
            special_cases  = ["s", "d", "ll", "m", "ve", "t", "re"]
            # lower-case 
            for cc in special_cases:
                transcr = transcr.replace("|\'" + cc, "\'" + cc)
                transcr = transcr.replace("|\'" + cc.upper(), "\'" + cc.upper())

            transcr = transcr.replace("|", " ")

            data += [(img, transcr)]
        return data

class IAMDataset_before_icdar(WordLineDataset):
    def __init__(self, basefolder, subset, segmentation_level, fixed_size, transforms):
        super().__init__(basefolder, subset, segmentation_level, fixed_size, transforms)
        self.setname = 'IAM'
        self.trainset_file = '{}/{}/set_split/trainset.txt'.format(self.basefolder, self.setname)
        self.valset_file = '{}/{}/set_split/validationset1.txt'.format(self.basefolder, self.setname)
        self.testset_file = '{}/{}/set_split/testset.txt'.format(self.basefolder, self.setname)
        self.line_file = '{}/{}/ascii/lines.txt'.format(self.basefolder, self.setname)
        self.word_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/words.txt" #'{}/{}/ascii/words.txt'.format(self.basefolder, self.setname)
        self.word_path = '{}/{}/words'.format(self.basefolder, self.setname)
        self.line_path = '{}/{}/lines'.format(self.basefolder, self.setname)
        #self.args =args
        # /cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/logs2
        #self.stopwords_path = '{}/{}/iam-stopwords'.format(self.basefolder, self.setname)
        super().__finalize__()

    def main_loader(self, subset, segmentation_level) -> list:
        
        def readFile(self,filePath):
            
            gt = []
            allFilterImages = os.listdir(self.basefolder)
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
                            
                            if 0:#subset == "train":
                                image_name = image_name[1:] 
                            
                            image_word = image_info[1]
                            
                            if image_name+".png" in allFilterImages:
                                imageNames[image_name] = image_word
                                gt.append((self.basefolder+image_name, image_word))
                                
                            #print("\n\t image_name =",image_name,"\t image_word:",image_word," is file:",image_name+".png" in allFilterImages)
                            #print(os.path.isfile(self.basefolder+image_name+".png")," len(allFilterImages):",len(allFilterImages)," \t:",self.basefolder+image_name+".png")
                            #input("check!!")
            
            #gt.append((img_path, transcr))
            return imageNames,gt               

        
        def gather_iam_info(self, set='train', level='word'):
            if subset == 'train':
                #valid_set = np.loadtxt(self.trainset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/train.uttlist', dtype=str)
                
                #imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.tr_va.gt.filter27") 
                
                #print("\n\t filtered train examples:",len(imageNames.keys())," gt len:",len(gt))

                #print(valid_set)
            elif subset == 'val':
                #valid_set = np.loadtxt(self.valset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/validation.uttlist', dtype=str)
            elif subset == 'test':
                #valid_set = np.loadtxt(self.testset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/test.uttlist', dtype=str)
                #imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.test.gt.filter27") 
                #print("\n\t filtered test examples:",len(imageNames.keys())," gt len:",len(gt))

                #print("\n\t filtered test examples:",list(imageNames.keys())[:10])
            else:
                raise ValueError
            if level == 'word':
                gtfile= self.word_file
                root_path = self.word_path
            elif level == 'line':
                gtfile = self.line_file
                root_path = self.line_path
            else:
                raise ValueError
            
            lengthCount = 0
            if 1:#subset == "val":
                gt = []

                for line in open(gtfile):
                    if not line.startswith("#"):
                        info = line.strip().split()
                        name = info[0]
                        name_parts = name.split('-')
                        pathlist = [root_path] + ['-'.join(name_parts[:i+1]) for i in range(len(name_parts))]
                        if level == 'word':
                            line_name = pathlist[-2]
                            del pathlist[-2]
                        elif level == 'line':
                            line_name = pathlist[-1]
                        form_name = '-'.join(line_name.split('-')[:-1])
                        
                        #if (info[1] != 'ok') or (form_name not in valid_set):
                        
                        if (level == 'word') and (info[1] != 'ok'):
                            continue
                        
                        if (form_name not in valid_set):
                            #print(line_name)
                            continue
                        
                        imgName = pathlist[-1]
                        transcr = ' '.join(info[8:])
                        img_path = self.basefolder + imgName
                                
                        if 0:
                            
                            """
                                this is disabled only for icdar
                            """
                            
                            if (subset == "train" or subset == "test") or (subset == "val"): #and (imgName in imageNames.keys()) :
                                #img_path = '/'.join(pathlist)
                                transcr = re.sub(r"[^a-zA-Z]+", '', transcr)
                                
                                #pattern = r"\b[^a-zA-Z0-9]+\b"
                                #transcr = re.sub(pattern, "", transcr)
                                
                            if transcr.isalpha(): #and len(transcr)<=10:# and
                                gt.append((img_path, transcr))
                        
                        if 0:
                            if transcr.isalpha(): #and len(transcr)<=10:# and
                                gt.append((img_path, transcr))
                        
                        if subset == "train" or subset == "val":            
                            gt.append((img_path, transcr))
                            
                        elif subset == "test":
                            if transcr.isalpha(): #and len(transcr)<=10:# and
                                gt.append((img_path, transcr))
                                                    
                        """
                        elif (subset == "val"):
                            if not contains_nonalphabets_iter(self,transcr): #word_contains_nonalphabets_regex(self,transcr):
                                gt.append((img_path, transcr))
                        """
                        
            print("\n\t 1.subset:",set," gt length:",len(gt)," original IAM")     
                        
            #logger.info(" gt length:%d",len(gt))
               
            """
            for _,text in gt:
                if len(text)>10:
                    lengthCount+=1
                    
            print("\n\t lengthCount:",lengthCount)
            """
            
            partialLoad = 0
            
            if partialLoad:
                print("\n\t 2.subset:",set," gt length:",len(gt)," original IAM")        

                return gt[:200]

            else:
                return gt

        info = gather_iam_info(self, subset, segmentation_level)
        
        data = []
        for i, (img_path, transcr) in enumerate(info):
            if i % 1000 == 0:
                print('imgs: [{}/{} ({:.0f}%)]'.format(i, len(info), 100. * i / len(info)))
            #

            try:
                
                #print("\n\t 1.reading:")
                
                img = img_io.imread(img_path + '.png')

                img = 1 - img.astype(np.float32) / 255.0
                
                #print("\n\t complete:")
                
                
                #print("\n\t _0_before_resize_ 1.img.shape:",img.shape)
                
                if 0:
                    viewImage(img,str(i)+"_0_before_resize_")

                
                img = image_resize(img, height=img.shape[0] // 2)



                if 0:
                    viewImage(img,str(i)+"_1_after_resize_")

                #print("\n\t _1_after_resize_ 2.img.shape:",img.shape)

            except:
                continue
                
            #except:
            #    print('Could not add image file {}.png'.format(img_path))
            #    continue

            # transform iam transcriptions
            transcr = transcr.replace(" ", "")
            # "We 'll" -> "We'll"
            special_cases  = ["s", "d", "ll", "m", "ve", "t", "re"]
            # lower-case 
            for cc in special_cases:
                transcr = transcr.replace("|\'" + cc, "\'" + cc)
                transcr = transcr.replace("|\'" + cc.upper(), "\'" + cc.upper())

            transcr = transcr.replace("|", " ")

            data += [(img, transcr,img_path + '.png')]
        return data

class IAMDataset1(WordLineDataset1):
    
    print("\n\t inside IAMDataset1")
    def __init__(self, basefolder, subset, segmentation_level, fixed_size, transforms):
        super().__init__(basefolder, subset, segmentation_level, fixed_size, transforms)
        self.setname = 'IAM'
        #self.trainset_file = '{}/{}/set_split/trainset.txt'.format(self.basefolder, self.setname)
        #self.valset_file = '{}/{}/set_split/validationset1.txt'.format(self.basefolder, self.setname)
        #self.testset_file = '{}/{}/set_split/testset.txt'.format(self.basefolder, self.setname)
        #self.line_file = '{}/{}/ascii/lines.txt'.format(self.basefolder, self.setname)
        self.word_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/words.txt" #'{}/{}/ascii/words.txt'.format(self.basefolder, self.setname)
        #self.word_path = '{}/{}/words'.format(self.basefolder, self.setname)
        #self.line_path = '{}/{}/lines'.format(self.basefolder, self.setname)
        #self.args =args

        #print("\n\t self.args =",args)
        
        #self.stopwords_path = '{}/{}/iam-stopwords'.format(self.basefolder, self.setname)
        super().__finalize__()

    def main_loader(self, subset, segmentation_level) -> list:
        
        def readFile(self,filePath):
            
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
                            
                            if 0:#subset == "train":
                                image_name = image_name[1:] 
                            
                            image_word = image_info[1]
                            
                            if 1:#image_name+".png" in allFilterImages:
                                imageNames[image_name] = image_word
                                gt.append((self.basefolder+image_name, image_word))
                                
                            #print("\n\t image_name =",image_name,"\t image_word:",image_word," is file:",image_name+".png" in allFilterImages)
                            #print(os.path.isfile(self.basefolder+image_name+".png")," len(allFilterImages):",len(allFilterImages)," \t:",self.basefolder+image_name+".png")
                            #input("check!!")
            
            #gt.append((img_path, transcr))
            return imageNames,gt               

        def word_contains_nonalphabets_regex(self,word):
            pattern = r'^[^a-zA-Z]+$'
            return bool(re.match(pattern, word))

        
        def contains_nonalphabets_iter(self,input_string):
            for char in input_string:
                if not char.isalpha():
                    return True
            return False
        
        
        def gather_iam_info(self, set='test', level='word'):
            
            if  subset == 'train':
                imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_train_data.txt")
            
            if subset == 'test':
                imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_test.txt")
            
            
            #print("\n\t self.args==",self.args)
            #partialLoad = 1

            if subset == 'test' or subset == 'train':
                #valid_set = np.loadtxt(self.testset_file, dtype=str)
                #valid_set = np.loadtxt('./utils/aachen_iam_split/test.uttlist', dtype=str)
                
                
                gt = []
                print("\n\t 1.HTR self.basefolder:",self.basefolder)
                for indx, imgName in enumerate(os.listdir(self.basefolder)):
                    # c06-091-02-05__166_line.png
                    
                    #print("\n\t indx:",indx," indx ==10:",indx ==10)
                    """       
                    if partialLoad and indx == 10:
                        break
                    """
                    if not imgName.endswith(".png"):
                        print("\n\t File do not end with .png!!!")
                        continue
                    
                    try:
                        text = imgName.split("_")[1]
                        text = text.split("_")[1]
                        text = text.split(".png")[0]
                        
                        if imgName in imageNamesDict.keys():
                            gt.append((self.basefolder+imgName,text))
                    except Exception as e:
                        
                        #print("\n\t Exception in reading imgName:",imgName)

                        text = imgName.split("_")[-1].split('.')[0]

                        if imgName in imageNamesDict.keys():
                            gt.append((self.basefolder+imgName,text))
                                            
                    #print("\n\t indx:",indx," imgName:",imgName," text:",text)
                
                #imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.test.gt.filter27") 
                #print("\n\t filtered test examples:",len(imageNames.keys())," gt len:",len(gt))

                #print("\n\t filtered test examples:",list(imageNames.keys())[:10])
            
            print("\n\t 1.subset:",set," gt length:",len(gt)," original IAM")                
        
            partialLoad = 0
            
            if partialLoad==1:
                
                print("\n\t 2.subset:",set," gt length:",len(gt)," original IAM")                

                return gt[:5]
            
            else:
                return gt


        info = gather_iam_info(self, subset, segmentation_level)
        
        data = []
        for i, (img_path, transcr) in enumerate(info):
            if i % 1000 == 0:
                print('imgs: [{}/{} ({:.0f}%)]'.format(i, len(info), 100. * i / len(info)))
            #

            try:
                #img = img_io.imread(img_path )
                
                #img = img_io.imread(img_path, as_gray=True, plugin='imageio') 

                img = img_io.imread(img_path)

                #viewImage(img,str(i)+"_1")


                img = 1 - img.astype(np.float32) / 255.0

                #print("\n\t _0_before_resize_ 1.img.shape:",img.shape)
                
                if 0:
                    viewImage(img,str(i)+"_0_before_resize_")

                img = image_resize(img, height=img.shape[0] // 2)
                                
                if 0:
                    viewImage(img,str(i)+"_1_after_resize_")

                #print("\n\t _1_after_resize_ 2.img.shape:",img.shape)


                #print("\n\t dtype:",type(img))

                #viewImage(img,str(i)+"_after_resize_")

                #print("\n\t 22.img.shape:",img.shape)

                
                #print("\n\t 1.img.shape =",img.shape)
            except Exception as e1:
                print("\n\t e1:",e1)
                continue
                

                
            #except:
            #    print('Could not add image file {}.png'.format(img_path))
            #    continue

            # transform iam transcriptions
            transcr = transcr.replace(" ", "")
            # "We 'll" -> "We'll"
            special_cases  = ["s", "d", "ll", "m", "ve", "t", "re"]
            # lower-case 
            for cc in special_cases:
                transcr = transcr.replace("|\'" + cc, "\'" + cc)
                transcr = transcr.replace("|\'" + cc.upper(), "\'" + cc.upper())

            transcr = transcr.replace("|", " ")

            data += [(img, transcr,img_path)]
            
        #print("\n\t data:",len(data[0]))
        #print("\n\t data:",data[0][1]," ",data[0][2])
        return data

class IAMDataset2(WordLineDataset):
    def __init__(self, basefolder, subset, segmentation_level, fixed_size, transforms):
        super().__init__(basefolder, subset, segmentation_level, fixed_size, transforms)
        self.setname = 'IAM'
        self.trainset_file = '{}/{}/set_split/trainset.txt'.format(self.basefolder, self.setname)
        self.valset_file = '{}/{}/set_split/validationset1.txt'.format(self.basefolder, self.setname)
        self.testset_file = '{}/{}/set_split/testset.txt'.format(self.basefolder, self.setname)
        self.line_file = '{}/{}/ascii/lines.txt'.format(self.basefolder, self.setname)
        self.word_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/words.txt" #'{}/{}/ascii/words.txt'.format(self.basefolder, self.setname)
        self.word_path = '{}/{}/words'.format(self.basefolder, self.setname)
        self.line_path = '{}/{}/lines'.format(self.basefolder, self.setname)
        #self.args =args

        #self.stopwords_path = '{}/{}/iam-stopwords'.format(self.basefolder, self.setname)
        super().__finalize__()

    def main_loader(self, subset, segmentation_level) -> list:#r06-143-04-09_635_garden.png
        
        
        def readFile(self,filePath):
            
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
                        image_name = parts[1].split(' ')[0]
                        image_word = parts[1].split(' ')[1]
                            
                        if 1:#image_name+".png" in allFilterImages:
                            imageNames[image_name] = image_word
                            gt.append((self.basefolder+image_name, image_word))
                                            
            #gt.append((img_path, transcr))
            return imageNames,gt               


    
        
        def gather_iam_info(self, set='test', level='word'):
            
            
            if  subset == 'train':
                
                fileName = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_train_data.txt"
                print("\n\t train fileName =",fileName)

                imageNamesDict,gt = readFile(self,fileName)
                
                #imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_train_data.txt")
            
                #print("\n\t imageNamesDict train:",len(imageNamesDict.keys()))
            
                #print(imageNamesDict)
            
            
            if subset == 'test':
                
                fileName = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_test_data.txt"
                
                print("\n\t test fileName =",fileName)

                # test_data_5_fold.txt
                imageNamesDict,gt = readFile(self,fileName)

                #imageNamesDict,_ = readFile(self,"./data/OovAllWritersTrainSets.txt")

                #imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_test.txt")
                #print("\n\t test:",len(imageNamesDict.keys()))

                #print("\n\t testFileName =",testFileName)
            
            
            if subset == 'test' or subset == 'train':
                                
                gt = []
                print("\n\t 1.HTR self.basefolder:",self.basefolder)
                for indx, imgName1 in enumerate(os.listdir(self.basefolder)):
                    
                    #print("\n\t imgName1:",imgName1)
                    if not imgName1.endswith(".jpg"):
                        print("\n\t File do not end with .png!!!")
                        continue
                    
                    #print("\n\t imgName1:",imgName1.split("_"))
                    
                    """
                    try:
                    """
                    """
                    if indx <=10:
                        print("imgName:",imgName)
                    """
                    if imgName1 in imageNamesDict.keys():
                        
                        imgName = imgName1
                        text = imageNamesDict[imgName]  
                        #print("\n\t text:",text)                                      
                        gt.append((self.basefolder+imgName1,text))
                    
                    #gt.append((self.basefolder+imgName,text))
                        
                    """    
                    except Exception as e:
                        
                        #print("\n\t Exception in reading imgName:",imgName)

                        exc_type, exc_obj, exc_tb = sys.exc_info()
                        fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
                        print("\n\t line number:", exc_tb.tb_lineno)


                        print("\n\t 1.exiting due to exception!!!:",e)

                        text = imgName.split("_")[-1].split('.')[0]
                        
                        if imgName1 in imageNamesDict.keys():
                            gt.append((self.basefolder+imgName,text))

                        exit()              
                        #gt.append((self.basefolder+imgName,text))
                                            
                    #print("\n\t indx:",indx," imgName:",imgName," text:",text)
                    """
                    
                    
                #imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.test.gt.filter27") 
                #print("\n\t filtered test examples:",len(imageNames.keys())," gt len:",len(gt))

                #print("\n\t filtered test examples:",list(imageNames.keys())[:10])
            
            print("\n\t 1.subset:",set," gt length:",len(gt)," IAMDataset2")                
            partialLoad = 0
            
            if partialLoad==1:
                
                print("\n\t 2.subset:",set," gt length:",len(gt)," original IAM")                

                return gt[:50]
            
            else:
                return gt

        info = gather_iam_info(self, subset, segmentation_level)
        
        
        print("\n\t info =",info[:10])
        
        
        data = []
        for i, (img_path, transcr) in enumerate(info):
            if i % 1000 == 0:
                print('imgs: [{}/{} ({:.0f}%)]'.format(i, len(info), 100. * i / len(info)))
            #

            try:
                
                try:
                    img = img_io.imread(img_path + '.png')
                except Exception as e:
                    img = img_io.imread(img_path)

                img = 1 - img.astype(np.float32) / 255.0
                #print("\n\t _0_before_resize_ 1.img.shape:",img.shape)
                
                if 0:
                    viewImage(img,str(i)+"_0_before_resize_")
                
                img = image_resize(img, height=img.shape[0] // 2)

                if 0:
                    viewImage(img,str(i)+"_1_after_resize_")

                #print("\n\t _1_after_resize_ 2.img.shape:",img.shape)

            except:
                print("\n\t exception while reading a file!!!")
                continue
                
            # transform iam transcriptions
            transcr = transcr.replace(" ", "")
            # "We 'll" -> "We'll"
            special_cases  = ["s", "d", "ll", "m", "ve", "t", "re"]
            # lower-case 
            for cc in special_cases:
                transcr = transcr.replace("|\'" + cc, "\'" + cc)
                transcr = transcr.replace("|\'" + cc.upper(), "\'" + cc.upper())

            transcr = transcr.replace("|", " ")

            data += [(img, transcr,img_path + '.png')]
        return data

class IAMDataset2ExtraLoader(WordLineDataset):
    def __init__(self, basefolder, subset, segmentation_level, fixed_size, transforms):
        super().__init__(basefolder, subset, segmentation_level, fixed_size, transforms)
        self.setname = 'IAM'
        self.trainset_file = '{}/{}/set_split/trainset.txt'.format(self.basefolder, self.setname)
        self.valset_file = '{}/{}/set_split/validationset1.txt'.format(self.basefolder, self.setname)
        self.testset_file = '{}/{}/set_split/testset.txt'.format(self.basefolder, self.setname)
        self.line_file = '{}/{}/ascii/lines.txt'.format(self.basefolder, self.setname)
        self.word_file = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/words.txt" #'{}/{}/ascii/words.txt'.format(self.basefolder, self.setname)
        self.word_path = '{}/{}/words'.format(self.basefolder, self.setname)
        self.line_path = '{}/{}/lines'.format(self.basefolder, self.setname)

        super().__finalize__()

    def main_loader(self, subset, segmentation_level) -> list:#r06-143-04-09_635_garden.png
        
        
        def readFile(self,filePath):
            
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
                        image_name = parts[1].split(' ')[0]
                        image_word = parts[1].split(' ')[1]
                            
                        if 1:#image_name+".png" in allFilterImages:
                            imageNames[image_name] = image_word
                            gt.append((self.basefolder+image_name, image_word))
                                            
            #gt.append((img_path, transcr))
            return imageNames,gt               


    
        
        def gather_iam_info(self, set='test', level='word'):
            
            
            if  subset == 'train':
                
                fileName = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_train_data.txt"
                print("\n\t train fileName =",fileName)

                imageNamesDict,gt = readFile(self,fileName)
                
                #imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_train_data.txt")
            
                #print("\n\t imageNamesDict train:",len(imageNamesDict.keys()))
            
                #print(imageNamesDict)
            
            
            if subset == 'test':
                
                fileName = "/cluster/datastore/aniketag/newWordStylist/WordStylist/gt/norwegian/norwegian_test_data.txt"
                
                print("\n\t test fileName =",fileName)

                # test_data_5_fold.txt
                imageNamesDict,gt = readFile(self,fileName)

                #imageNamesDict,_ = readFile(self,"./data/OovAllWritersTrainSets.txt")

                #imageNamesDict,_ = readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/5_fold_test.txt")
                #print("\n\t test:",len(imageNamesDict.keys()))

                #print("\n\t testFileName =",testFileName)
            
            
            if subset == 'test' or subset == 'train':
                                
                gt = []
                print("\n\t 1.HTR self.basefolder:",self.basefolder)
                for indx, imgName1 in enumerate(os.listdir(self.basefolder)):
                    
                    #print("\n\t imgName1:",imgName1)
                    if not imgName1.endswith(".jpg"):
                        print("\n\t File do not end with .jpg!!!")
                        continue
                    
                    #print("\n\t imgName1:",imgName1.split("_"))
                    
                    """
                    try:
                    """
                    """
                    if indx <=10:
                        print("imgName:",imgName)
                    """
                    if imgName1 in imageNamesDict.keys():
                        
                        imgName = imgName1
                        text = imageNamesDict[imgName]  
                        #print("\n\t text:",text)                                      
                        gt.append((self.basefolder+imgName1,text))
                    
                    #gt.append((self.basefolder+imgName,text))
                        
                    """    
                    except Exception as e:
                        
                        #print("\n\t Exception in reading imgName:",imgName)

                        exc_type, exc_obj, exc_tb = sys.exc_info()
                        fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
                        print("\n\t line number:", exc_tb.tb_lineno)


                        print("\n\t 1.exiting due to exception!!!:",e)

                        text = imgName.split("_")[-1].split('.')[0]
                        
                        if imgName1 in imageNamesDict.keys():
                            gt.append((self.basefolder+imgName,text))

                        exit()              
                        #gt.append((self.basefolder+imgName,text))
                                            
                    #print("\n\t indx:",indx," imgName:",imgName," text:",text)
                    """
                    
                    
                #imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.test.gt.filter27") 
                #print("\n\t filtered test examples:",len(imageNames.keys())," gt len:",len(gt))

                #print("\n\t filtered test examples:",list(imageNames.keys())[:10])
            
            print("\n\t 1.subset:",set," gt length:",len(gt)," IAMDataset2")                
            partialLoad = 0
            
            if partialLoad==1:
                
                print("\n\t 2.subset:",set," gt length:",len(gt)," original IAM")                

                return gt[:50]
            
            else:
                return gt

        info = gather_iam_info(self, subset, segmentation_level)
        
        
        print("\n\t info =",info[:10])
        
        
        data = []
        for i, (img_path, transcr) in enumerate(info):
            if i % 1000 == 0:
                print('imgs: [{}/{} ({:.0f}%)]'.format(i, len(info), 100. * i / len(info)))
            #

            try:
                
                try:
                    img = img_io.imread(img_path + '.png')
                except Exception as e:
                    img = img_io.imread(img_path)

                img = 1 - img.astype(np.float32) / 255.0
                #print("\n\t _0_before_resize_ 1.img.shape:",img.shape)
                
                if 0:
                    viewImage(img,str(i)+"_0_before_resize_")
                
                img = image_resize(img, height=img.shape[0] // 2)

                if 0:
                    viewImage(img,str(i)+"_1_after_resize_")

                #print("\n\t _1_after_resize_ 2.img.shape:",img.shape)

            except:
                print("\n\t exception while reading a file!!!")
                continue
                
            # transform iam transcriptions
            transcr = transcr.replace(" ", "")
            # "We 'll" -> "We'll"
            special_cases  = ["s", "d", "ll", "m", "ve", "t", "re"]
            # lower-case 
            for cc in special_cases:
                transcr = transcr.replace("|\'" + cc, "\'" + cc)
                transcr = transcr.replace("|\'" + cc.upper(), "\'" + cc.upper())

            transcr = transcr.replace("|", " ")

            data += [(img, transcr,img_path + '.png')]
        return data
