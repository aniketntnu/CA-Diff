"""
    This code is for the following paper:
    
    Sheng He and Lambert Schomaker
    GR-RNN: Global-Context Residual Recurrent Neural Networks for Writer Identification
    Pattern Recognition
    
    @email: heshengxgd@gmail.com
    @author: Sheng He
    @Github: https://github.com/shengfly/writer-identification
    
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler

import dataloader as dset
#import GRRNN as net
import GRRNNModified as net 

import numpy as np
import os

import torch
from PIL import Image

from base import extract_features

class LabelSomCE(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self,x,target,smoothing=0.1):
		confidence = 1.0 - smoothing
		logprobs = F.log_softmax(x,dim=-1)
		nll_loss = - logprobs.gather(dim=-1,index=target.unsqueeze(1))
		nll_loss = nll_loss.squeeze(1)
		smooth_loss = -logprobs.mean(dim=-1)
		loss = confidence * nll_loss + smoothing * smooth_loss

		return loss.mean()

def download(folder,thetarfile):
    import urllib.request
    import tarfile
    ftpstream = urllib.request.urlopen(thetarfile)
    thetarfile = tarfile.open(fileobj=ftpstream, mode="r|gz")
    thetarfile.extractall(folder)
    thetarfile.close()
    
def download_cerug(folder):
    thetarfile = "https://www.ai.rug.nl/~sheng/writerset/CERUG-EN-train-images.tar.gz"
    download(folder,thetarfile)
    thetarfile = "https://www.ai.rug.nl/~sheng/writerset/CERUG-EN-test-images.tar.gz"
    download(folder,thetarfile)

def download_firemaker(folder):
    thetarfile = "https://www.ai.rug.nl/~sheng/writerset/Firemaker-train-images.tar.gz"
    download(folder,thetarfile)
    thetarfile = "https://www.ai.rug.nl/~sheng/writerset/Firemaker-test-images.tar.gz"
    download(folder,thetarfile)
    
class DeepWriter_Train:
    def __init__(self,dataset='CERUG-EN',imgtype='png',mode='vertical'):
    
        self.dataset = dataset
        self.folder = dataset
        self.savePath = "/cluster/datastore/aniketag/writerClassification/writer-identification/trainData/"
        #self.labelfolder = 'dataset/'
        
        if not os.path.exists(self.folder):
            if dataset == 'CERUG-EN':
                download_cerug(dataset)
            elif dataset == 'Firemaker':
                download_firemaker(dataset)
            else:
                print('****** Warning: the dataset %s does not existed!******'%dataset)
                print('Please go to the following website to check how to download the dataset:')
                print('https://www.ai.rug.nl/~sheng/writeridataset.html')
                print('*'*20)
                raise ValueError('Dataset: %s does not existed!'%dataset)
        
        self.labelfolder = self.folder
        self.train_folder = self.folder+'/train/'
        self.test_folder = self.folder+'/test/'
        
        self.imgtype=imgtype
        self.mode = mode
        self.device = 'cuda:0'
        self.scale_size=(64,128)
        
        if self.device == 'cuda:0':
            torch.backends.cudnn.benchmark = True
        
        if self.dataset == 'CVL':
            self.imgtype = 'tif'
        
        self.model_dir = 'model'
        if not os.path.exists(self.model_dir):
            #raise ValueError('Model directory: %s does not existed'%self.model_dir)
            os.mkdir(self.model_dir)#raise ValueError('Model directory: %s does not existed'%self.model_dir)
        
        basedir = 'GRRNN_WriterIdentification_dataset_'+self.dataset+'_model_'+self.mode+'_aug_16'
        self.logfile= basedir + '.log'
        self.modelfile = basedir
        self.batch_size = 2 #512
        
        """
        self.csv_path = "/cluster/datastore/aniketag/allData/IAM/output_split.csv",
        self.labelfolder = "/cluster/datastore/aniketag/allData/wordStylist//allCrops_preprocess//"
        """
        
        self.labelfolder = "/cluster/datastore/aniketag/allData//IAM/allLinesCrop/" # "/cluster/datastore/aniketag/allData/wordStylist//allCrops_preprocess//"
        self.csv_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/lineWriter.csv"

        if 0:
            train_set = dset.DatasetFromFolder2(dataset=self.dataset,
                            labelfolder = self.labelfolder,
                            foldername=self.train_folder,
                            imgtype=self.imgtype,
                            scale_size=self.scale_size,
                            is_training = True)
            
        else:
            train_set = dset.DatasetFromFolder2(self.csv_path,self.labelfolder)

        
        self.training_data_loader = DataLoader(dataset=train_set, num_workers=0,
                                               batch_size=self.batch_size, shuffle=False)
        
        if 0:
            test_set = dset.DatasetFromFolder2(dataset=self.dataset,
                            labelfolder = self.labelfolder,
                            foldername=self.test_folder,imgtype=self.imgtype,
                            scale_size=self.scale_size,
                            is_training = False)
        else:
            test_set = dset.DatasetFromFolder2(self.csv_path,self.labelfolder)
            

        self.testing_data_loader = DataLoader(dataset=test_set, num_workers=0, 
                           batch_size=self.batch_size, shuffle=False)
        
        num_class = 672 #train_set.num_writer
        self.model = net.GrnnNet1(1,num_classes=num_class,mode=self.mode).to(self.device)
        
        self.model1 =  nn.Sequential(nn.Linear(1024, 128),
                              nn.ReLU(),
                              nn.Dropout(p=0.1),
                              nn.Linear(128, 64),
                              nn.ReLU(),
                              nn.Dropout(p=0.1),
                              nn.Linear(64, num_class)).to(self.device)

        
        #     self.backbone = models.resnet18("/cluster/datastore/aniketag/writerClassification/writer-identification/resnet18-5c106cde.pth")#models.resnet18(pretrained=True)

        #self.model = net.VGGnet().to(self.device)
        
        #self.criterion = nn.CrossEntropyLoss()
        self.criterion = LabelSomCE()
        self.optimizer = optim.Adam(self.model.parameters(),lr=0.0001,weight_decay=1e-4) 
        self.scheduler = lr_scheduler.StepLR(self.optimizer,step_size=10,gamma=0.5)
                
    def save_tensor_as_images(self, tensor, folder_path):
        for i in range(tensor.shape[0]):
            img = tensor[i]
            print("\nTensor shape at iteration", i, ":", img.shape)

            # Assuming your tensor is named 'tensor'
            min_value = torch.min(tensor)
            max_value = torch.max(tensor)

            print("Minimum value:", min_value.item())
            print("Maximum value:", max_value.item())

            img = img.permute(1, 2, 0)
            print("After permutation, img shape:", img.shape)

            img = img.cpu().detach().numpy()
            print("After converting to NumPy array, img shape:", img.shape)
            print("Data type of img:", img.dtype)

            img = np.squeeze(img)


            img = (img * 255).astype(np.uint8)
            print("After scaling and converting data type, img shape:", img.shape)
            print("Data type of img:", img.dtype)
            #img = np.dstack((img,img,img)) 

            img = Image.fromarray(img)
            print("After creating PIL image, img mode:", img.mode)

            img_name = f'image_{i}.png'
            img.save(f'{folder_path}/{img_name}')                
                
    def train(self,epoch):
        self.model.train()
        losstotal = []
        
        for iteration,batch in enumerate(self.training_data_loader,1):
            inputs = batch[0].to(self.device).float()
            target = batch[1].type(torch.long).to(self.device)
        
        
            self.optimizer.zero_grad()
            print("\n\t inputs.shape:",inputs.shape," target.shape:",target.shape)
            #print("\n\t target.shape:",target)

            #self.save_tensor_as_images(inputs, self.savePath)
            
            #inputs = inputs.squeeze()
            print("\n\t 2.inputs.shape:",inputs.shape," target.shape:",target.shape)

            inputs, target = extract_features(inputs, target, "LINES_METHOD")

            logits = self.model1(inputs)

            print("\n\t logits.shape:",logits.shape," target.shape:",target.shape)
            train_loss= self.criterion(logits,target)

            losstotal.append(train_loss.item())
            
            #print("\n\t loss:",train_loss.item()," \t iteration:",iteration)
            train_loss.backward()
            self.optimizer.step()
        
        
        with open(self.logfile,'a') as fp:
            fp.write('Training epoch %d avg loss is: %.6f\n'%(epoch,np.mean(losstotal)))
        print('Traing epoch:',epoch,'  avg loss is:',np.mean(losstotal))

   
    def test(self,epoch,during_train=True):
        self.model.eval()
        
        if not during_train:
            self.load_model(epoch)

        top1 = 0
        top5 = 0
        ntotal=0
        
        for iteration,batch in enumerate(self.testing_data_loader,1):
            inputs = batch[0].to(self.device).float()
            target = batch[1].to(self.device).long()
            #print("\n\t inputs.shape:",inputs.shape)
            logits = self.model(inputs)
            
            #print("\n\t 1.logits =",logits.shape,"\t target.shape:",target.shape)
            logits = logits.argmax(dim=1)
            #print("\n\t 2.logits =",logits.shape,"\t target.shape:",target.shape)

            pred = logits.argmax()
            accuracy = (pred == target).float().mean()
            correct = (pred == target).sum().item()
            #print("\n\t accuracy =",accuracy.item()," \t correct:",correct)
            #res = self.accuracy(logits,target)
            #top1 += res[0]
            #top5 += res[1]
            
            ntotal += inputs.size(0)
        

        top1 /= float(ntotal)
        top5 /= float(ntotal)
    
        print('Testing on epoch: %d has accuracy: top1: %.2f '%(epoch,100*accuracy.item()))
        with open(self.logfile,'a') as fp:
            fp.write('Testing epoch %d accuracy is: top1: %.2f \n'%(epoch,100*accuracy))

    def check_exists(self,epoch):
        model_out_path = self.model_dir + '/' + self.modelfile + '-model_epoch_{}.pth'.format(epoch)
        return os.path.exists(model_out_path)
    
    def checkpoint(self,epoch):
        model_out_path = self.model_dir + '/' + self.modelfile + '-model_epoch_{}.pth'.format(epoch)
        torch.save(self.model.state_dict(),model_out_path)
    
    
    def load_model(self,epoch):
        model_out_path = self.model_dir + '/' + self.modelfile + '-model_epoch_{}.pth'.format(epoch)
        self.model.load_state_dict(torch.load(model_out_path,map_location=self.device))
        print('Load model successful')
                
    def train_loops(self,start_epoch,num_epoch):
        #if self.check_exists(num_epoch): return
        if start_epoch > 0:
            self.load_model(start_epoch-1)
        
        for epoch in range(start_epoch,num_epoch):

             
            self.train(epoch)
            self.checkpoint(epoch)
            self.test(epoch)

            self.scheduler.step()
        
    def accuracy(self,output,target,topk=(1,)):
        with torch.no_grad():
            maxk = max(topk)
            #_,pred = output.topk(maxk,1,True,True)
            #_,pred = output.topk(1,1,True,True)
            
            #print("\n\t output.shape:",output.shape)
            pred = output.argmax()
            pred = pred.t()
            print("\n\t pred:",pred," target:",target)
            
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            
            res = []
            for k in topk:
                correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
                res.append(correct_k.data.cpu().numpy())
        
        return res
                        
                        
                
                
if __name__ == '__main__':
	
    modelist = ['vertical','horzontal']
    mode = modelist[1]
    
    mod = DeepWriter_Train(dataset='CERUG-EN',mode=mode)
    mod.train_loops(0,2000)




					




