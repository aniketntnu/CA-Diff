import numpy as np 
from skimage import io as img_io
from utils.word_dataset import WordLineDataset
from utils.auxilary_functions import image_resize, centered
import os
import re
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
        #self.args =args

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

        def word_contains_nonalphabets_regex(self,word):
            pattern = r'^[^a-zA-Z]+$'
            return bool(re.match(pattern, word))

        
        def contains_nonalphabets_iter(self,input_string):
            for char in input_string:
                if not char.isalpha():
                    return True
            return False
        
        
        def gather_iam_info(self, set='train', level='word'):
            if subset == 'train':
                #valid_set = np.loadtxt(self.trainset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/train.uttlist', dtype=str)
                
                imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.tr_va.gt.filter27") 
                
                print("\n\t filtered train examples:",len(imageNames.keys())," gt len:",len(gt))

                #print(valid_set)
            elif subset == 'val':
                #valid_set = np.loadtxt(self.valset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/validation.uttlist', dtype=str)
            elif subset == 'test':
                #valid_set = np.loadtxt(self.testset_file, dtype=str)
                valid_set = np.loadtxt('./utils/aachen_iam_split/test.uttlist', dtype=str)
                imageNames,gt=readFile(self,"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/gan.iam.test.gt.filter27") 
                print("\n\t filtered test examples:",len(imageNames.keys())," gt len:",len(gt))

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
            
            if subset == "val":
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
                        
                        if (subset == "train" or subset == "test") or (subset == "val"): #and (imgName in imageNames.keys()) :
                            #img_path = '/'.join(pathlist)
                            
                            transcr = re.sub(r"[^a-zA-Z]+", '', transcr)

                            gt.append((img_path, transcr))
                        """
                        elif (subset == "val"):
                            if not contains_nonalphabets_iter(self,transcr): #word_contains_nonalphabets_regex(self,transcr):
                                gt.append((img_path, transcr))
                        """
            print("\n\t 1.subset:",set," gt length:",len(gt)," test IAM")                
                            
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
