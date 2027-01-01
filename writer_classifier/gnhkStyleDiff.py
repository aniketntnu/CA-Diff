"""
    This code is for the following paper:
    
    Sheng He and Lambert Schomaker
    GR-RNN: Global-Context Residual Recurrent Neural Networks for Writer Identification
    Pattern Recognition
    
    @email: heshengxgd@gmail.com
    @author: Sheng He
    @Github: https://github.com/shengfly/writer-identification
    
"""
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import pickle
import dataloaderICDAR1 as dset
import GRRNNModifiedWord as net 

print("1.")

import numpy as np
import os

import torch
from PIL import Image


from base import extract_features

print("2.")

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
        #self.savePath = "/cluster/datastore/aniketag/writerClassification/writer-identification/trainData/"
        #self.labelfolder = 'dataset/'
        
        self.writerEmbeddings = dict()
        
        if 0:#not os.path.exists(self.folder):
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
        else:
            print("\n\t downloading skipped!!")
        
        
        self.labelfolder = self.folder
        self.train_folder = self.folder+'/train/'
        self.test_folder = self.folder+'/test/'
        
        self.imgtype=imgtype
        self.mode = mode
        self.device = 'cuda:1'
        self.scale_size=(64,128)
        
        if self.device == 'cuda:1':
            torch.backends.cudnn.benchmark = True
        
        if self.dataset == 'CVL':
            self.imgtype = 'tif'
        
        self.model_dir = 'model'
        if not os.path.exists(self.model_dir):
            #raise ValueError('Model directory: %s does not existed'%self.model_dir)
            os.mkdir(self.model_dir)#raise ValueError('Model directory: %s does not existed'%self.model_dir)
        
        basedir = 'GRRNN_WriterIdentification_dataset_'+self.dataset+'_model_'+self.mode+'_oct_20'
        #self.logfile=   './allLogs/Mse_text_Phos_condi_FromScratchSameWriterCVL_2.log'
        self.logfile=   './allLogs/gnhk.log'

        self.modelfile = basedir
        self.batch_size = 512

        self.labelfolderTrain = "/cluster/datastore/aniketag/allData/GNHK/allCrops_preprocess1//"
        
        #self.labelfolderTest1 = self.labelfolderTrain #"/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res_1/"
        #self.labelfolderTest2 = "/cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res_1/"
        
        """
            1st generated synthetic data
        """
                
        #self.labelfolderTest2= "/cluster/datastore/aniketag/allData/syntheticData/train/Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter/"
        
        """ 
            2. 2nd generated synthetic data
        """
        #self.labelfolderTest2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/GNHKPhase2/Diffpen/GNHKPhase2/"
        #self.labelfolderTest2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/GNHKPhase2/styleDiff/GNHKPhase2/"

        self.labelfolderTest2 = "/cluster/datastore/aniketag/allData/syntheticData/train//icdar2025/IAM/SSAD/GnhkClean//"

        
        #self.labelfolderTest2 = "//cluster/datastore/aniketag/allData/CVL/cvlText_icpr//"  
        
        #self.labelfolderTest2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/CVL/styCrossAttentionTrain10Head/"
        #"/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/"
        # Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter/
        
        self.TrainFile = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/gnhk_1_ocr.csv"
        self.testFile = self.TrainFile #"/cluster/datastore/aniketag/writerClassification/writer-identification/data/gnhk_1_ocr.csv" 
        
        #"./data/trainWrtClsForEmbd.csv" #"./data/gan_iam_tr_va_gt.csv" #"/cluster/datastore/aniketag/writerClassification/writer-identification/data1/gt_Mse_text_Phos_condi_FromScratchSameWriter.csv" #  
        #self.testFile = self.TrainFile #"./data/gan_iam_syntheticWordStylist_va_gt2.csv" #self.TrainFile #"./data/testWrtClsForEmbd.csv" "./data/gan_iam_syntheticTest_va_gt2.csv" #

        print("\n\t labelfolder:",self.labelfolder)
        print("\n\t self.TrainFile =",self.TrainFile)
        print("\n\t self.testFile =",self.testFile)
                
        if 0:
            train_set = dset.DatasetFromFolder2(dataset=self.dataset,
                            labelfolder = self.labelfolder,
                            foldername=self.train_folder,
                            imgtype=self.imgtype,
                            scale_size=self.scale_size,
                            is_training = True)
            
        else:
            train_set = dset.DatasetFromFolder2GnHK(self.TrainFile,self.labelfolderTrain,0)

        
        self.training_data_loader = DataLoader(dataset=train_set, num_workers=4,
                                               batch_size=self.batch_size, shuffle=True)
        
        print("\n\t train folder length:",len(self.training_data_loader))
        
        
        if 0:
            test_set = dset.DatasetFromFolder2(dataset=self.dataset,
                            labelfolder = self.labelfolder,
                            foldername=self.test_folder,imgtype=self.imgtype,
                            scale_size=self.scale_size,
                            is_training = False)
        else:
            
            print("\n\t test data from:",self.labelfolderTest2," \t tot examples:",len(os.listdir(self.labelfolderTest2)))
            
            test_set1 = dset.DatasetFromFolder2GnHK(self.testFile,self.labelfolderTest2,0)
            
            
            
            #test_set2 = dset.DatasetFromFolder2(self.testFile,self.labelfolderTest2,0)



        self.testing_data_loader1 = DataLoader(dataset=test_set1, num_workers=4, 
                           batch_size=self.batch_size, shuffle=False)
        """
        self.testing_data_loader2 = DataLoader(dataset=test_set2, num_workers=4, 
                           batch_size=self.batch_size, shuffle=False)
        """
        print("\n\t test1:",len(self.testing_data_loader1))#," test2:",len(self.testing_data_loader2))
        
        num_class = 515

        self.model = net.mobilenet_v2(1,num_class+1).to(self.device) 

        #self.model = net.VGGnet1(1,num_class).to(self.device)

        #self.model = net.VGGnet1(1,num_class+1).to(self.device)

        #self.model = torch.load("/cluster/datastore/aniketag/writerClassification/writer-identification/model/wordStylist.pt")
        #self.model.state_dict(torch.load("/cluster/datastore/aniketag/writerClassification/writer-identification/model/wordStylist.pt"))

        if 0:
            modelPath = "/cluster/datastore/aniketag/writerClassification/writer-identification/modelOldBackUp/wordStylist2.pt"
            print("\n\t modelPath =",modelPath)
            self.model.load_state_dict(torch.load(modelPath))
        

        #self.model = net.VGGnet().to(self.device)
        #self.criterion = nn.CrossEntropyLoss()
                
        self.criterion = LabelSomCE()
        
        print("\n\t self.criterion:",self.criterion)
        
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
                

    def readFlags(self,flagPath):
        
        with open(flagPath,"r") as f:
            stopValue = int(f.readline())
        
        return stopValue

                
                
    def train(self,epoch):
        self.model.train()
        losstotal = []
        
        for iteration,batch in enumerate(self.training_data_loader,1):
            
            
            stopValue = self.readFlags("./Flags/stopFlag.txt")

            if stopValue == 0:
                #logger.info('Stopping Epoch stopValue:%s',stopValue)
                print("\n\t stopping training as stopValue =",stopValue)
                exit()

            inputs = batch[0].to(self.device).float()
            target = batch[1].type(torch.long).to(self.device).long()

            dummyTarget = target.clone()
            dummyTarget = dummyTarget.cpu().detach().numpy().tolist()
    
            #print("\n\t 2.dummyTarget:",dummyTarget)
            
            inputs = inputs.squeeze(1)

            
            
            self.optimizer.zero_grad()
            
            logits,intermediate_output,_ = self.model(inputs)
            
            #print("\n\t intermediate_output.shape:",intermediate_output.shape)  
            
            for wrtID in dummyTarget:
                
                if wrtID not in self.writerEmbeddings.keys():
                    self.writerEmbeddings[wrtID] = intermediate_output.cpu().detach().numpy()
                else:
                    pass
                
            writerCount = len(self.writerEmbeddings.keys())
            """
            if writerCount == 515:
                
                with open("./genFiles/writerClassificationEmbeddingsGNHK.pkl","wb") as f:
                    pickle.dump(self.writerEmbeddings,f)
                
                exit()
                print("\n\t exiting!!!")
            else:
                print("\n\t writerCount =",writerCount)
            """
            #print("\n\t logits.len:",logits.size,"\t intermediate_output.shape:",intermediate_output.size," target.shape:",target.shape)

            #print("\n\t logits.shape:",logits.shape,"\t intermediate_output.shape:",intermediate_output.shape," target.shape:",target.shape)
            
            train_loss= self.criterion(logits,target)

            losstotal.append(train_loss.item())
            
            #print("\n\t loss:",train_loss.item()," \t iteration:",iteration)
            train_loss.backward()
            self.optimizer.step()
        
        with open(self.logfile,'a') as fp:
            fp.write('Training epoch %d avg loss is: %.6f\n'%(epoch,np.mean(losstotal)))
        print('Traing epoch:',epoch,'  avg loss is:',np.mean(losstotal))


    def test(self, epoch, dataLoader, during_train=True):
        self.model.eval()

        if not during_train:
            self.load_model(epoch)

        rows = []

        top1 = 0
        top5 = 0
        ntotal=0


        with torch.no_grad():
            for iteration, batch in enumerate(dataLoader, 1):

                stopValue = self.readFlags("./Flags/stopFlag.txt")
                if stopValue == 0:
                    print("\n\t stopping testing as stopValue =", stopValue)
                    exit()

                inputs = batch[0].to(self.device).float()
                target = batch[1].to(self.device).long()
                filenames = batch[2]   # <<< IMPORTANT

                inputs = inputs.squeeze(1)

                logits, _, _ = self.model(inputs)

                res,confidences = self.accuracy(logits,target,topk=(1))
                top1 += res[0]
                #top5 += res[1]
                
                ntotal += inputs.size(0)


                preds = torch.argmax(logits, dim=1)

                for fname, pred, gt in zip(filenames, preds, target):
                    pred = pred.item()
                    gt = gt.item()
                    correct = int(pred == gt)

                    rows.append([
                        fname,
                        pred,
                        gt,
                        correct
                    ])

        # write CSV

        top1 /= float(ntotal)
        top5 /= float(ntotal)
    
        print('Testing on epoch: %d has accuracy: top1: %.2f top5: %.2f'%(epoch,top1*100,top5*100))
        
        top1_acc = top1 * 100
        top5_acc = top5 * 100

        csv_path = f"./predictions/predictions_epoch_{epoch}_{top1_acc}.csv"

        if 1:
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "prediction", "ground_truth", "correct"])
                writer.writerows(rows)

        print(f"Saved prediction CSV to {csv_path}")



    def test1(self,epoch,dataLoader,during_train=True):
        self.model.eval()
        
        if not during_train:
            self.load_model(epoch)

        top1 = 0
        top5 = 0
        ntotal=0
        
        csv_path = f"./predictions/predictions_epoch_{epoch}.csv"
        rows = []

        
        for iteration,batch in enumerate(dataLoader,1): # self.testing_data_loader
            
            
            stopValue = self.readFlags("./Flags/stopFlag.txt")

            if stopValue == 0:
                #logger.info('Stopping Epoch stopValue:%s',stopValue)
                print("\n\t stopping training as stopValue =",stopValue)
                exit()

                    
            
            #print("\n\t target =",batch[1])

            inputs = batch[0].to(self.device).float()
            target = batch[1].to(self.device).long()

            filenames = batch[2]   # <<< IMPORTANT

            inputs = inputs.squeeze(1)

            logits,intermediate_output,_ = self.model(inputs)
            
            res,confidences = self.accuracy(logits,target,topk=(1))
            top1 += res[0]
            #top5 += res[1]
            
            ntotal += inputs.size(0)
        
            preds = torch.argmax(logits, dim=1)

            for fname, pred, gt in zip(filenames, preds, target):
                pred = pred.item()
                gt = gt.item()
                correct = int(pred == gt)

                rows.append([
                    fname,
                    pred,
                    gt,
                    correct
                ])

        
        
        if 1:
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "prediction", "ground_truth", "correct"])
                writer.writerows(rows)

        print(f"Saved prediction CSV to {csv_path}")


        top1 /= float(ntotal)
        top5 /= float(ntotal)
    
        print('Testing on epoch: %d has accuracy: top1: %.2f top5: %.2f'%(epoch,top1*100,top5*100))
        """
        with open(self.logfile,'a') as fp:
            fp.write('Testing epoch %d accuracy is: top1: %.2f top5: %.2f\n'%(epoch,top1*100,top5*100))
        """


    def accuracy(self,output,target,topk=(1,)):
        with torch.no_grad():
            maxk = 1 #max(topk)
            _,pred = output.topk(maxk,1,True,True)
            
            confidences = torch.max(torch.softmax(output,dim=1),dim=1)[0]
            
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            #print("\n\t 1.correct =",correct," pred.shape:",pred.shape)
            res = []
            
            k=1
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            #print("\n\t 1.correct_k =",correct_k," pred:",pred.shape)

            #input("check!!!")


            res.append(correct_k.data.cpu().numpy())

            
            
        return res,confidences


    def check_exists(self,epoch):
        model_out_path = self.model_dir + '/' + self.modelfile + '-model_epoch_{}.pth'.format(epoch)
        return os.path.exists(model_out_path)
    
    def checkpoint(self,epoch):
        
        #model_out_path = self.model_dir + '/' +"Mse_text_Phos_condi_FromScratchSameWriterCVL_wordStylist.pt"
        
        #model_out_path = "./model/icdar/cvl/styCrossAttentionTrain10Head.pt"
        #model_out_path = "./model/icdar/gnhk/gnhkFeatureExtractionTest.pt"
        model_out_path = "./model/icdar/gnhk/gnhkFeatureExtractionStyleDiff_1.pt"

        torch.save(self.model.state_dict(),model_out_path)
    
    
    def load_model(self,epoch):
        #model_out_path = self.model_dir + '/' + self.modelfile + '-model_epoch_{}.pth'.format(epoch)

        #model_out_path = "./model/icdar/gnhk/gnhkFeatureExtractionTest.pt"
        model_out_path = "./model/icdar/gnhk/gnhkFeatureExtractionStyleDiff_1.pt"

        self.model.load_state_dict(torch.load(model_out_path,map_location=self.device))
        print('Load model successful')
                
    def train_loops(self,start_epoch,num_epoch):
        #if self.check_exists(num_epoch): return
        if start_epoch > 0:
            self.load_model(start_epoch-1)
            print("loaded")
            
            #input("model loaded!!!")
            
            
        # /cluster/datastore/aniketag/allData/syntheticData/train/ckpt_Word_10head_7res
        for epoch in range(start_epoch,num_epoch):


            print("\n\t diffusion test Accuracy")
            
            self.test(epoch,self.testing_data_loader1)
            self.train(epoch)
            self.checkpoint(epoch)
            
            #print("\n\t HWT test accuracy")
            #print("\n\t HiGan test accuracy")
            # self.test(epoch,self.testing_data_loader2)
            #input("check!!!")

            self.scheduler.step()                        
                
                
if __name__ == '__main__':
    
	
    modelist = ['vertical','horzontal']
    mode = modelist[1]
    print("1.")
    mod = DeepWriter_Train(dataset='CERUG-EN',mode=mode)
    mod.train_loops(0,2000)




					




