import io,os
import numpy as np
from skimage import io as img_io
import torch
from torch.utils.data import Dataset
from os.path import isfile
from skimage.transform import resize
from utils.auxilary_functions import image_resize, centered 
from utils.auxilary_functions import viewImage
#import torchvision
from PIL import Image

import tqdm

#import sys
#import numpy as np
#from PIL import Image


class WordLineDataset(Dataset):
    #
    # TODO list:
    #
    #   Create method that will print data statistics (min/max pixel value, num of channels, etc.)   
    '''
    This class is a generic Dataset class meant to be used for word- and line- image datasets.
    It should not be used directly, but inherited by a dataset-specific class.
    '''
    def __init__(self, 
        basefolder: str = 'datasets/',                #Root folder
        subset: str = 'all',                          #Name of dataset subset to be loaded. (e.g. 'all', 'train', 'test', 'fold1', etc.)
        segmentation_level: str = 'line',             #Type of data to load ('line' or 'word')
        fixed_size: tuple =(128, None),               #Resize inputs to this size
        transforms: list = None,                      #List of augmentation transform functions to be applied on each input
        character_classes: list = None,               #If 'None', these will be autocomputed. Otherwise, a list of characters is expected.
        ):
        #self.args = args
        self.basefolder = basefolder
        self.subset = subset
        self.segmentation_level = segmentation_level
        self.fixed_size = fixed_size
        self.transforms = transforms
        self.setname = None                             # E.g. 'IAM'. This should coincide with the folder name
        self.stopwords = []
        self.stopwords_path = None
        self.character_classes = character_classes
        self.savePathForImg = "./dump/"
        #self.args =args

        print("\n\t i am WordLineDataset")

    def __finalize__(self):
        '''
        Will call code after descendant class has specified 'key' variables
        and ran dataset-specific code
        /cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/dump
        '''
        #assert(self.setname is not None)
        if self.stopwords_path is not None:
            for line in open(self.stopwords_path):
                self.stopwords.append(line.strip().split(','))
            self.stopwords = self.stopwords[0]
        
        #save_file = './saved_datasets/{}_{}_{}.pt'.format(self.subset, self.segmentation_level, self.setname) #dataset_path + '/' + set + '_' + level + '_IAM.pt'
        save_file = "/cluster/datastore/aniketag/allData/diffPen//saved_GNHK_data//train_word_GNHK.pt"
        
        #print("\n\t save_file:",save_file)
        #save_file = './saved_datasets/test_word_IAM.pt'
        #save_file = './saved_datasets/train_word_IAM_b.pt'
        
        if 1:#self.subset!="train":#isfile(save_file) is False:
            print("\n\t 0.calling mailLoader for ",self.subset)

            data = self.main_loader(self.subset, self.segmentation_level)
            #torch.save(data, save_file)   #Uncomment this in 'release' version
        else:
            print("loading old data:",save_file)
            data = torch.load(save_file)
        self.data = data
        
        print("\n\t self.data[0]:",len(self.data[0])," data samples loaded")
        
        if self.character_classes is None:
            res = set()
             #compute character classes given input transcriptions
             
            try:
                for _,transcr,_,_ in tqdm.tqdm(data):
                    res.update(list(transcr))
            except Exception as e:
                
                try:
                    for _,transcr in tqdm.tqdm(data):
                        res.update(list(transcr))
                except Exception as e:
                    for _,transcr,_ in tqdm.tqdm(data):
                        res.update(list(transcr))
                
                
            res = sorted(list(res))
            print('Character classes: {} ({} different characters)'.format(res, len(res)))
            self.character_classes = res
        #END FINALIZE

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index][0]
        
        if isinstance(img, Image.Image):
            img = np.array(img)

        
        transcr = self.data[index][1] #" " + self.data[index][1] + " "
        
        try:
            path = self.data[index][2]
        except Exception as e:
            path = ""
        
        #print("\n\t index:",index," path:",path," transcr:",transcr," img.dtype:",type(img))
        
        fheight, fwidth = self.fixed_size[0], self.fixed_size[1]

        if self.subset == 'train':
            #nwidth = int(np.random.uniform(.75, 1.25) * img.shape[1])
            #nheight = int((np.random.uniform(.9, 1.1) * img.shape[0] / img.shape[1]) * nwidth)
            #nwidth = int(np.random.uniform(.95, 1.0) * fwidth)
            #nheight = int(np.random.uniform(.95, 1.0) * fheight)
            
            nheight, nwidth = img.shape[0], img.shape[1]

        else:
            #nheight, nwidth = img.size[0], img.size[1

            nheight, nwidth = img.shape[0], img.shape[1]
            #nheight, nwidth = fheight, fwidth
            
        if 0:
            viewImage(img,str(index)+"_2_before_image_resize_",self.savePathForImg,transcr)


        nheight, nwidth = max(4, min(fheight-16, nheight)), max(8, min(fwidth-32, nwidth))
        
        #print("\n\t 0.nheight:",nheight," nwidth:",nwidth,"2_before_image_resize_ img.shape:",img.shape)
        
        img = image_resize(img, height=int(1.0 * nheight), width=int(1.0 * nwidth))

        #print("\n\t 3_after_image_resize_ img.shape:",img.shape)
        
        if 0:
            viewImage(img,str(index)+"_3_after_image_resize_",self.savePathForImg,transcr)
        

    
        img = centered(img, (fheight, fwidth), border_value=0.0)
        
        #print("\n\t 04.img.shape:",img.shape)

        if 0:
            viewImage(img,str(index)+"_3_centered_",self.savePathForImg,transcr)

        
        if self.transforms is not None:
            for tr in self.transforms:
                if np.random.rand() < .5:
                    img = tr(img)
                    #print("\n\t 05.img.shape:",img.shape)

                    
        # pad with zeroes
        #img = centered(img, (fheight, fwidth), np.random.uniform(.2, .8, size=2), border_value=0.0)
        
        #print("\n\t 1.type:",type(img))
        #print('Before normalize: ', img.min(), img.max())

        
        img = torch.Tensor(img).float().unsqueeze(0)

        #print('After normalize: ', img.min(), img.max())

        #print("\n\t 2.type:",type(img)," dtype:",img.dtype)

    
        #print("\n\t path:",path)
        
        return img, transcr,path


class WordLineDatasetSynthetic(Dataset):
    #
    # TODO list:
    #
    #   Create method that will print data statistics (min/max pixel value, num of channels, etc.)   
    '''
    This class is a generic Dataset class meant to be used for word- and line- image datasets.
    It should not be used directly, but inherited by a dataset-specific class.
    '''
    def __init__(self, 
        basefolder: str = 'datasets/',                #Root folder
        subset: str = 'all',                          #Name of dataset subset to be loaded. (e.g. 'all', 'train', 'test', 'fold1', etc.)
        segmentation_level: str = 'line',             #Type of data to load ('line' or 'word')
        fixed_size: tuple =(128, None),               #Resize inputs to this size
        transforms: list = None,                      #List of augmentation transform functions to be applied on each input
        character_classes: list = None,               #If 'None', these will be autocomputed. Otherwise, a list of characters is expected.
        ):
        #self.args = args
        self.basefolder = basefolder
        self.subset = subset
        self.segmentation_level = segmentation_level
        self.fixed_size = fixed_size
        self.transforms = transforms
        self.setname = None                             # E.g. 'IAM'. This should coincide with the folder name
        self.stopwords = []
        self.stopwords_path = None
        self.character_classes = character_classes
        self.savePathForImg = "./dump/"
        #self.args =args

        print("\n\t i am WordLineDataset")

    def __finalize__(self):
        '''
        Will call code after descendant class has specified 'key' variables
        and ran dataset-specific code
        /cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/dump
        '''
        #assert(self.setname is not None)
        if self.stopwords_path is not None:
            for line in open(self.stopwords_path):
                self.stopwords.append(line.strip().split(','))
            self.stopwords = self.stopwords[0]
        
        #save_file = './saved_datasets/{}_{}_{}.pt'.format(self.subset, self.segmentation_level, self.setname) #dataset_path + '/' + set + '_' + level + '_IAM.pt'
        save_file = "/cluster/datastore/aniketag/allData/diffPen//saved_GNHK_data//train_word_GNHK.pt"
        
        #print("\n\t save_file:",save_file)
        #save_file = './saved_datasets/test_word_IAM.pt'
        #save_file = './saved_datasets/train_word_IAM_b.pt'
        
        if 1:#isfile(save_file) is False:
            print("\n\t 0.calling mailLoader synthetic")

            data = self.main_loader(self.subset, self.segmentation_level)
            #torch.save(data, save_file)   #Uncomment this in 'release' version
        else:
            print("loading old data:",save_file)
            data = torch.load(save_file)
        self.data = data
        
        print("\n\t self.data[0]:",len(self.data[0])," data samples loaded")
        
        if self.character_classes is None:
            res = set()
             #compute character classes given input transcriptions
             
            try:
                for _,transcr,_,_ in tqdm.tqdm(data):
                    res.update(list(transcr))
            except Exception as e:
                for _,transcr,_ in tqdm.tqdm(data):
                    res.update(list(transcr))
                
                
            res = sorted(list(res))
            print('Character classes: {} ({} different characters)'.format(res, len(res)))
            self.character_classes = res
        #END FINALIZE

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index][0]
        
        if isinstance(img, Image.Image):
            img = np.array(img)

        
        transcr = self.data[index][1] #" " + self.data[index][1] + " "
        
        try:
            path = self.data[index][2]
        except Exception as e:
            path = ""
        
        #print("\n\t index:",index," path:",path," transcr:",transcr," img.dtype:",type(img))
        
        fheight, fwidth = self.fixed_size[0], self.fixed_size[1]

        if self.subset == 'train':
            #nwidth = int(np.random.uniform(.75, 1.25) * img.shape[1])
            #nheight = int((np.random.uniform(.9, 1.1) * img.shape[0] / img.shape[1]) * nwidth)
            #nwidth = int(np.random.uniform(.95, 1.0) * fwidth)
            #nheight = int(np.random.uniform(.95, 1.0) * fheight)
            
            nheight, nwidth = img.shape[0], img.shape[1]

        else:
            #nheight, nwidth = img.size[0], img.size[1

            nheight, nwidth = img.shape[0], img.shape[1]
            #nheight, nwidth = fheight, fwidth
            
        if 0:
            viewImage(img,str(index)+"_2_before_image_resize_",self.savePathForImg,transcr)


        nheight, nwidth = max(4, min(fheight-16, nheight)), max(8, min(fwidth-32, nwidth))
        
        #print("\n\t 0.nheight:",nheight," nwidth:",nwidth,"2_before_image_resize_ img.shape:",img.shape)
        
        img = image_resize(img, height=int(1.0 * nheight), width=int(1.0 * nwidth))

        #print("\n\t 3_after_image_resize_ img.shape:",img.shape)
        
        if 0:
            viewImage(img,str(index)+"_3_after_image_resize_",self.savePathForImg,transcr)
        

    
        img = centered(img, (fheight, fwidth), border_value=0.0)
        
        #print("\n\t 04.img.shape:",img.shape)

        if 0:
            viewImage(img,str(index)+"_3_centered_",self.savePathForImg,transcr)

        
        if self.transforms is not None:
            for tr in self.transforms:
                if np.random.rand() < .5:
                    img = tr(img)
                    #print("\n\t 05.img.shape:",img.shape)

                    
        # pad with zeroes
        #img = centered(img, (fheight, fwidth), np.random.uniform(.2, .8, size=2), border_value=0.0)
        
        #print("\n\t 1.type:",type(img))
        #print('Before normalize: ', img.min(), img.max())

        
        img = torch.Tensor(img).float().unsqueeze(0)

        #print('After normalize: ', img.min(), img.max())

        #print("\n\t 2.type:",type(img)," dtype:",img.dtype)

    
        #print("\n\t path:",path)
        
        return img, transcr,path



class WordLineDataset1(Dataset):
    #
    # TODO list:
    #
    #   Create method that will print data statistics (min/max pixel value, num of channels, etc.)   
    '''
    This class is a generic Dataset class meant to be used for word- and line- image datasets.
    It should not be used directly, but inherited by a dataset-specific class.
    '''
    def __init__(self, 
        basefolder: str = 'datasets/',                #Root folder
        subset: str = 'all',                          #Name of dataset subset to be loaded. (e.g. 'all', 'train', 'test', 'fold1', etc.)
        segmentation_level: str = 'line',             #Type of data to load ('line' or 'word')
        fixed_size: tuple =(128, None),               #Resize inputs to this size
        transforms: list = None,                      #List of augmentation transform functions to be applied on each input
        character_classes: list = None,               #If 'None', these will be autocomputed. Otherwise, a list of characters is expected.
        ):
        #self.args = args
        self.basefolder = basefolder
        self.subset = subset
        self.segmentation_level = segmentation_level
        self.fixed_size = fixed_size
        self.transforms = transforms
        self.setname = None                             # E.g. 'IAM'. This should coincide with the folder name
        self.stopwords = []
        self.stopwords_path = None
        self.character_classes = character_classes
        #self.args =args
        print("\n\t i am WordLineDataset1")
    def __finalize__(self):
        '''
        Will call code after descendant class has specified 'key' variables
        and ran dataset-specific code
        '''
        #assert(self.setname is not None)
        if self.stopwords_path is not None:
            for line in open(self.stopwords_path):
                self.stopwords.append(line.strip().split(','))
            self.stopwords = self.stopwords[0]
        save_file = './saved_datasets/{}_{}_{}.pt'.format(self.subset, self.segmentation_level, self.setname) #dataset_path + '/' + set + '_' + level + '_IAM.pt'
        if isfile(save_file) is False:
            print("\n\t 1.calling mailLoader")
            data = self.main_loader(self.subset, self.segmentation_level)
            #torch.save(data, save_file)   #Uncomment this in 'release' version
        else:
            print("loading old data:",save_file)
            data = torch.load(save_file)
        self.data = data
        if self.character_classes is None:
            res = set()
             #compute character classes given input transcriptions
             
            try:
                for _,transcr,_ in tqdm.tqdm(data):
                    res.update(list(transcr))
            except Exception as e:
                for _,transcr in tqdm.tqdm(data):
                    res.update(list(transcr))
                
                
            res = sorted(list(res))
            print('Character classes: {} ({} different characters)'.format(res, len(res)))
            self.character_classes = res
        #END FINALIZE

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        
        #print("\n\t inside")
        
        img = self.data[index][0]
        transcr = self.data[index][1] #" " + self.data[index][1] + " "
        
        try:
            path = self.data[index][2]
        except Exception as e:
            path = ""
        fheight, fwidth = self.fixed_size[0], self.fixed_size[1]

        if self.subset == 'train':
            #nwidth = int(np.random.uniform(.75, 1.25) * img.shape[1])
            #nheight = int((np.random.uniform(.9, 1.1) * img.shape[0] / img.shape[1]) * nwidth)
            #nwidth = int(np.random.uniform(.95, 1.0) * fwidth)
            #nheight = int(np.random.uniform(.95, 1.0) * fheight)
            
            nheight, nwidth = img.shape[0], img.shape[1]

        else:
            nheight, nwidth = img.shape[0], img.shape[1]
            #nheight, nwidth = fheight, fwidth


        if 0:
            viewImage(img,str(index)+"_2_before_image_resize_")

        nheight, nwidth = max(4, min(fheight-16, nheight)), max(8, min(fwidth-32, nwidth))

        #print("\n\t 0.nheight:",nheight," nwidth:",nwidth,"2_before_image_resize_ img.shape:",img.shape)

        #print("\n\t nheight:",nheight," nwidth:",nwidth)
        img = image_resize(img, height=int(1.0 * nheight), width=int(1.0 * nwidth))

        #print("\n\t 3_after_image_resize_ img.shape:",img.shape)


        if 0:
            viewImage(img,str(index)+"_3_after_image_resize_")

        #print("\n\t 3.img.shape:",img.shape)

        #print("\n\t 255 * centered unable!!!")
        img = centered(img, (fheight, fwidth), border_value=0.0)

        if 0:
            viewImage(img,str(index)+"_3_centered_")
        
        #print("\n\t 4.img.shape:",img.shape)

        
        if self.transforms is not None:
            for tr in self.transforms:
                if np.random.rand() < .5:
                    img = tr(img)
                    #print("\n\t augmentation 5.img.shape:",img.shape)
                    
        #img = torch.Tensor(img).float().unsqueeze(0)

        #import torchvision.transforms as transforms

        #print('Before normalize: ', img.min(), img.max())

        #img = (img - img.min()) / (img.max() - img.min())


        #print('After normalize: ', img.min(), img.max())

        
        from torchvision import transforms as transforms
        
        img_transform = transforms.ToTensor()

        #print("\n\t 1.type:",type(img))
        #print('Before normalize: ', img.min(), img.max())
        #print("\n\t before")
        img = img_transform(img)
        #print("\n\t 2.type:",type(img)," dtype:",img.dtype)
        #print('After normalize: ', img.min(), img.max())
        #print("\n\t after")
        #viewImage(img,str(index)+"_3_torch_centered_")

        
        #print("\n\t path:",path)
        
        return img, transcr,path




class LineListIO(object):
    '''
    Helper class for reading/writing text files into lists.
    The elements of the list are the lines in the text file.
    '''
    @staticmethod
    def read_list(filepath, encoding='ascii'):        
        if not os.path.exists(filepath):
            raise ValueError('File for reading list does NOT exist: ' + filepath)
        
        linelist = []        
        if encoding == 'ascii':
            transform = lambda line: line.encode()
        else:
            transform = lambda line: line 

        with io.open(filepath, encoding=encoding) as stream:            
            for line in stream:
                line = transform(line.strip())
                if line != '':
                    linelist.append(line)                    
        return linelist

    @staticmethod
    def write_list(file_path, line_list, encoding='ascii', 
                   append=False, verbose=False):
        '''
        Writes a list into the given file object
        
        file_path: the file path that will be written to
        line_list: the list of strings that will be written
        '''                
        mode = 'w'
        if append:
            mode = 'a'
        
        with io.open(file_path, mode, encoding=encoding) as f:
            if verbose:
                line_list = tqdm.tqdm(line_list)
              
            for l in line_list:
                #f.write(unicode(l) + '\n')   Python 2
                f.write(l + '\n')

