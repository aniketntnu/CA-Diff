import argparse
import logging

import os
import numpy as np
import torch.cuda
import torch.nn as nn
from torch.utils.data import DataLoader,ConcatDataset
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
from utils.auxilary_functions import viewImage
cudnn.benchmark = True


from utils.iam_dataset import IAMDataset,IAMDataset2
from utils.rimes_dataset import RimesDataset

from configOOV import *

from models import HTRNet
from utils.auxilary_functions import affine_transformation

import torch.nn.functional as F

"""
python3 -u train_htr_multiData_OOV_training.py >>./logs3/OovAllWritersTrainSet_fold_5_again.txt
cd /cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices
source /cluster/datastore/aniketag//allEnv/newDiffusion/bin/activate
cd /cluster/datastore/aniketag/newWordStylist/WordStylist/
"""

loadPrevPath = ""#"/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/oovBackUp.pt" # "./temp_icpr_protocol_training.pt"

logging.basicConfig(format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger('HTR-Experiment::train')
logger.info('--- Running HTR Training ---')
# argument parsing
parser = argparse.ArgumentParser()
# - train arguments
parser.add_argument('--learning_rate', '-lr', type=float, default=1e-3,
                    help='lr')
parser.add_argument('--solver_type', '-st', choices=['SGD', 'Adam'], default='Adam',
                    help='Which solver type to use. Possible: SGD, Adam. Default: Adam')
parser.add_argument('--display', action='store', type=int, default=10,
                    help='The number of iterations after which to display the loss values. Default: 100')
parser.add_argument('--gpu_id', '-gpu', action='store', type=int, default='0',
                    help='The ID of the GPU to use. If not specified, training is run in CPU mode.')
parser.add_argument('--scheduler', action='store', type=str, default='mstep')
parser.add_argument('--dataset', action='store', type=str, default='IAM')
parser.add_argument('--remove_spaces', action='store_true')
parser.add_argument('--resize', action='store_true')
parser.add_argument('--head_layers', action='store', type=int, default=3)
parser.add_argument('--head_type', action='store', type=str, default='rnn')

parser.add_argument('--loadPrev', type=int, default=0)
parser.add_argument('--extraLoader',  type=int, default=1,help = "This mode is there to load more than one dataloader")
parser.add_argument('--loadPrevPath', type=str, default= loadPrevPath,help = "Path for loading and using oreviously trained models")
parser.add_argument('--removeNonAlpha', type=int, default=1,help ="Keep only alphabets") # diffFile

args = parser.parse_args()
# 
print("\n\t args:",args)

gpu_id = args.gpu_id
logger.info('###########################################')

# prepare datset loader


aug_transforms = [lambda x: affine_transformation(x, s=.1)]

if args.dataset == 'IAM':
    myDataset = IAMDataset
    dataset_folder = iamImageFolder #'/usr/share/datasets_ianos'
elif args.dataset == 'RIMES':
    myDataset = RimesDataset
    dataset_folder = '/usr/share/datasets_ianos'
else:
    raise NotImplementedError


if args.dataset == 'IAM':

    
    #train_set = myDataset(dataset_folder, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    #train_set = myDataset(dataset_folder, 'train', level, fixed_size=fixed_size, transforms=None)

    #classes = train_set.character_classes
    #print('# training lines ' + str(train_set.__len__()))
    
    
    """
    test_set = myDataset(dataset_folder, 'test', level, fixed_size=fixed_size, transforms=None)
    print('# testing lines ' + str(test_set.__len__()))
    """

    #testPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWriters/"
    #testPath = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr/OovAllWritersTestSet/"


    testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet1/"
    
    #testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet1/"

    
    test_set1 = IAMDataset2(testPath, 'test', level, fixed_size=fixed_size, transforms=None)

    #testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet2/"

    testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet2/"
    test_set2 = IAMDataset2(testPath, 'test', level, fixed_size=fixed_size, transforms=None)


    testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet3/"
    
    #testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/"

    test_set3 = IAMDataset2(testPath, 'test', level, fixed_size=fixed_size, transforms=None)

    testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet4/"
    
    #testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet4/"

    test_set4 = IAMDataset2(testPath, 'test', level, fixed_size=fixed_size, transforms=None)
    
    testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet5/"
    
    #testPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet5/"

    test_set5 = IAMDataset2(testPath, 'test', level, fixed_size=fixed_size, transforms=None)

    #test_set = myDataset(dataset_folder, 'test', level, fixed_size=fixed_size, transforms=None)
    
    test_set = ConcatDataset([test_set1,test_set2,test_set3,test_set4,test_set5])
    
    print('# testing lines ' + str(test_set.__len__()))

    val_set = myDataset(dataset_folder, 'val', level, fixed_size=fixed_size, transforms=None)
    print('# validation lines ' + str(val_set.__len__()))
    #test_set = train_set



if args.extraLoader:
                
    print("\n\t dataloader for synthetic batch extraTrainSet")
    ## batch2
    
    ############################################################################################################   
    #path1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhos_onlyWordTrain_ShortSampling/"
    
    #path1 = "/cluster/datastore/aniketag/allData/syntheticData/train//Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter/"
    
    #path1 = "/cluster/datastore/aniketag/allData/syntheticData/train/wordStylistAuthorModel/"
    
    #path1 = "//cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWriters/"

    path1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet1/"
    ############################################################################################################   

    #path1 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet1/"

    print("\n\t folderPath:",path1)
    
    extraTranSet1 = IAMDataset2(path1, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet:",len(extraTranSet1))
   
    ############################################################################################################   
    
    #path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhos_onlyWordTrain/"
    
    #path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//exp//sameWriterRepalce2/"
    
    #path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet1//"
    
    path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet2/"
    ############################################################################################################   

    #path2 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet2/"

    print("\n\t folderPath:",path2)
    
    extraTranSet2 = IAMDataset2(path2, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet2:",len(extraTranSet2))
    
    
    path3 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet3/"

    #path3 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/"

    #path3 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet3/"


    print("\n\t folderPath:",path3)
    
    extraTranSet3 = IAMDataset2(path3, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet3:",len(extraTranSet3))


    path4 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet4/"

    #path4 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet4/"


    print("\n\t folderPath:",path4)
    
    extraTranSet4 = IAMDataset2(path4, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet4:",len(extraTranSet4))
    
    path5 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//OovAllWritersTrainSet5/"

    #path5 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr//WordStylistOovAllWritersTrainSet5/"


    print("\n\t folderPath:",path5)
    
    extraTranSet5 = IAMDataset2(path5, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet4:",len(extraTranSet5))

    
    """
    """
    """
    path3 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhosSidOnePlus1/"
    
    print("\n\t folderPath:",path3)

    extraTranSet3 = IAMDataset1(path3, 'test', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet3:",len(extraTranSet3))

    
    path4 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhosSidOnePlus3/"
    
    print("\n\t folderPath:",path4)
    
    extraTranSet4 = IAMDataset1(path4, 'test', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet4:",len(extraTranSet4))

    path5 = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhosSidOnePlus4/"
    
    print("\n\t folderPath:",path5)
    
    extraTranSet5 = IAMDataset1(path5, 'test', level, fixed_size=fixed_size, transforms=aug_transforms)

    print("\n\t extraTranSet5:",len(extraTranSet5))
    """
logger.info('Loading dataset.')

"""
   aniketag@hiof.no
    Alizee2811@*
    
    
"""


    
if args.extraLoader:

    #combined_dataset = ConcatDataset([train_set, extraTranSet1,extraTranSet2,extraTranSet3,extraTranSet4,extraTranSet5])

    #combined_dataset = ConcatDataset([train_set, extraTranSet1])

    combined_dataset = ConcatDataset([extraTranSet1,extraTranSet2,extraTranSet3,extraTranSet4,extraTranSet5])
    
    #combined_dataset = ConcatDataset([extraTranSet1])


else:
    try:
        combined_dataset = ConcatDataset([train_set])
    except Exception as e:
        pass

print("\n\t Total training combined len:",len(combined_dataset))
    
classes = ' _ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'

classes = '_' + ''.join(classes)
classes = ' '+ ''.join(classes)
cdict = {c:i for i,c in enumerate(classes)}
icdict = {i:c for i,c in enumerate(classes)}

print("\n\t classes:",classes)
print("\n\t cdict:",cdict)


# augmentation using data sampler
train_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
if val_set is not None:
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=8)
    
    
"""
    IAM train set is used as a test set for OOV training
"""
    
#test_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=8)

test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=8)


# load CNN
logger.info('Preparing Net...')

if args.head_layers > 0:
    head_cfg = (head_cfg[0], args.head_layers)

head_type = args.head_type

net = HTRNet(cnn_cfg, head_cfg, len(classes), head=head_type, flattening=flattening, stn=stn)
net.cuda(args.gpu_id)

if os.path.isfile(loadPrevPath):
    
    net.load_state_dict(torch.load(loadPrevPath))
    
    print("Loading OCR model complete:",loadPrevPath)
    

ctc_loss = lambda y, t, ly, lt: nn.CTCLoss(reduction='sum', zero_infinity=True)(F.log_softmax(y, dim=2), t, ly, lt) /batch_size

#ctc_loss = lambda y, t, ly, lt: nn.CTCLoss(reduction='mean', zero_infinity=True)(F.log_softmax(y, dim=2), t, ly, lt)

#restart_epochs = 40 #max_epochs // 6

nlr = args.learning_rate

parameters = list(net.parameters())
optimizer = torch.optim.AdamW(parameters, nlr, weight_decay=0.00005)

if 'mstep' in args.scheduler:
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(.5*max_epochs), int(.75*max_epochs)])
elif 'cos' in args.scheduler:
    restart_epochs = int(args.scheduler.replace('cos', ''))
    if not isinstance(restart_epochs, int):
        print('define restart epochs as cos40')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, restart_epochs)
else:
    print('not supported scheduler! choose eithe mstep or cos')

def train(epoch):


    net.train()
    closs = []
    for iter_idx, (img, transcr,imgPath) in enumerate(train_loader):
        
        with open("./flagOCR.txt","r") as f:
            f = int(f.read())
        
        #print("\n\t flag:",f)
        
        if f == 0:

            print("exit(")
            exit()
            break
        else:
            pass
        
        optimizer.zero_grad()

        """
        savePathForImg = "./temp/train/"
        for tempIndx in range(img.shape[0]):
            viewImage(img[tempIndx],tempIndx,savePathForImg,transcr[tempIndx])
        
        """
        
        
        img = Variable(img.cuda(gpu_id))

        with torch.no_grad():
            rids = torch.BoolTensor(torch.bernoulli(.33 * torch.ones(img.size(0))).bool())
            if sum(rids) > 1 :
                img[rids] += (torch.rand(img[rids].size(0)).view(-1, 1, 1, 1) * 1.0 * torch.randn(img[rids].size())).to(img.device)

        img = img.clamp(0,1)

        if head_type == "both":
            output, aux_output = net(img)
        else:
            output = net(img)

        act_lens = torch.IntTensor(img.size(0)*[output.size(0)])
        labels = torch.IntTensor([cdict[c] for c in ''.join(transcr)])
        label_lens = torch.IntTensor([len(t) for t in transcr])

        loss_val = ctc_loss(output.cpu(), labels, act_lens, label_lens)
        closs += [loss_val.item()]

        if head_type == "both":
            loss_val += 0.1 * ctc_loss(aux_output.cpu(), labels, act_lens, label_lens)
      

        loss_val.backward()

        optimizer.step()


        # mean runing errors??
        if iter_idx % args.display == args.display-1:
            logger.info('Epoch %d, Iteration %d: %f', epoch, iter_idx+1, sum(closs)/len(closs))
                    
            
            closs = []

            net.eval()

            tst_img, tst_transcr,imgFullPath = test_set.__getitem__(np.random.randint(test_set.__len__()))
            #print('orig:: ' + tst_transcr)
            with torch.no_grad():
                timg = Variable(tst_img.cuda(gpu_id)).unsqueeze(0)

                tst_o = net(timg)
                if head_type == 'both':
                    tst_o = tst_o[0]

                tdec = tst_o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
                tt = [v for j, v in enumerate(tdec) if j == 0 or v != tdec[j - 1]]
                #print('gdec:: ' + ''.join([icdict[t] for t in tt]).replace('_', ''))

            net.train()

    if 0:#len(closs) > 0 :
        logger.info('Epoch %d, Iteration %d: %f', epoch, iter_idx+1, sum(closs)/len(closs))
            


import editdistance
# slow implementation
def test(epoch, tset='test'):
    net.eval()

    if tset=='test':
        loader = test_loader
    elif tset=='val':
        loader = val_loader
    else:
        print("not recognized set in test function")

    logger.info('Testing ' + tset + ' set at epoch %d', epoch)

    tdecs = []
    transcrs = []
    
    # from utils.auxilary_functions import viewImage
    
    
    for (img, transcr,imgPath) in loader:
        
        """
        savePathForImg = "./temp/test/"
        for tempIndx in range(img.shape[0]):
            viewImage(img[tempIndx],tempIndx,savePathForImg,transcr[tempIndx])
        """ 
        
        img = Variable(img.cuda(gpu_id))
        with torch.no_grad():
            o = net(img)
        tdec = o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
        tdecs += [tdec]
        transcrs += list(transcr)

    tdecs = np.concatenate(tdecs)

    cer, wer = [], []
    cntc, cntw = 0, 0
    for tdec, transcr in zip(tdecs, transcrs):
        transcr = transcr.strip()
        tt = [v for j, v in enumerate(tdec) if j == 0 or v != tdec[j - 1]]
        dec_transcr = ''.join([icdict[t] for t in tt]).replace('_', '')
        dec_transcr = dec_transcr.strip()
        dec_transcr = dec_transcr.replace(" ","")

        # calculate CER and WER
        cc = float(editdistance.eval(dec_transcr, transcr))
        ww = float(editdistance.eval(dec_transcr.split(' '), transcr.split(' ')))
        cntc += len(transcr)
        cntw +=  len(transcr.split(' '))
        cer += [cc]
        wer += [ww]

    cer = sum(cer) / cntc
    wer = sum(wer) / cntw

    print("\n\t CER at epoch:",epoch," CER:",cer)
    print("\n\t WER at epoch:",epoch," WER:",cer)

    logger.info('CER at epoch %d: %f', epoch, cer)
    logger.info('WER at epoch %d: %f', epoch, wer)

    with open("./old_testing_4head_1res_IamOfficialSplit_textPhos_onlyWordTrain.result", "a") as file:
        file.write("\n\t CER at epoch: {} CER: {}".format(epoch, cer))
        file.write("\n\t WER at epoch: {} WER: {}".format(epoch, wer))

    net.train()


def test_both(epoch, tset='test'):
    net.eval()

    if tset=='test':
        loader = test_loader
    elif tset=='val':
        loader = val_loader
    else:
        print("not recognized set in test function")

    logger.info('Testing ' + tset + ' set at epoch %d', epoch)

    tdecs_rnn = []
    tdecs_cnn = []
    #tdecs_merge = []
    transcrs = []
    for (img, transcr,_) in loader:
        img = Variable(img.cuda(gpu_id))
        with torch.no_grad():
            o, aux_o = net(img)

        tdec = o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
        tdecs_rnn += [tdec]

        tdec = aux_o.argmax(2).permute(1, 0).cpu().numpy().squeeze()
        tdecs_cnn += [tdec]

        #tdec = (o + aux_o).argmax(2).permute(1, 0).cpu().numpy().squeeze()
        #tdecs_merge += [tdec]

        transcrs += list(transcr)

    cases = ['rnn', 'cnn'] #, 'merge']
    tdecs_list = [np.concatenate(tdecs_rnn), np.concatenate(tdecs_cnn)] #, np.concatenate(tdecs_merge)]

    for case, tdecs in zip(cases, tdecs_list):
        logger.info('Case: %s', case)
        cer, wer = [], []
        cntc, cntw = 0, 0
        for tdec, transcr in zip(tdecs, transcrs):
            transcr = transcr.strip()
            tt = [v for j, v in enumerate(tdec) if j == 0 or v != tdec[j - 1]]
            dec_transcr = ''.join([icdict[t] for t in tt]).replace('_', '')
            dec_transcr = dec_transcr.strip()
            dec_transcr = dec_transcr.replace(" ","")

            # calculate CER and WER
            cc = float(editdistance.eval(dec_transcr, transcr))
            ww = float(editdistance.eval(dec_transcr.split(' '), transcr.split(' ')))
            cntc += len(transcr)
            cntw +=  len(transcr.split(' '))
            cer += [cc]
            wer += [ww]

        cer = sum(cer) / cntc
        wer = sum(wer) / cntw

        print("\n\t case:",case)
        
        print("\n\t CER at epoch:",epoch," CER:",cer)
        print("\n\t WER at epoch:",epoch," WER:",cer)

        
        logger.info('CER at epoch %d: %f', epoch, cer)
        logger.info('WER at epoch %d: %f', epoch, wer)
        
        with open("./old_testing_4head_1res_IamOfficialSplit_textPhos_onlyWordTrain.result", "a") as file:
            file.write("\n\t CER at epoch: {} CER: {}".format(epoch, cer))
            file.write("\n\t WER at epoch: {} WER: {}".format(epoch, wer))

        
        

    net.train()

cnt = 1
logger.info('Training:')
#test(0)
for epoch in range(1, max_epochs + 1):

    """
    for iter_idx, (img, transcr,imgPath) in enumerate(train_loader):
        
        print("\n\t img:",img.shape)
        continue

    print("\n\t done!!!")
    exit()
    """

    with open("./flagOCR.txt","r") as f:
        f = int(f.read())
    
    #print("\n\t flag:",f)
    
    if f == 0:

        print("exit(")
        exit()
        break
    else:
        pass
    
    if epoch % 10 == 0 or epoch==1:
        if head_type=="both":
            if 0:#val_set is not None:
                test_both(epoch, 'val')
            test_both(epoch, 'test')
        else:
            if 0:#val_set is not None:
                test(epoch, 'val')
            test(epoch, 'test')

    
    train(epoch)
    
    
    scheduler.step()

    if epoch % 10 == 0:
        
        logger.info('Saving net after %d epochs', epoch)
        #torch.save(net.cpu().state_dict(), './oov_2_fold_2nd.pt')
        net.cuda(gpu_id)


    if 'cos' in args.scheduler:
        if epoch % restart_epochs == 0:
            parameters = list(net.parameters())
            optimizer = torch.optim.AdamW(parameters, nlr, weight_decay=0.00005)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, restart_epochs)

"""
python3 -u train_htr_multiData_OOV_training.py >./logs3/OovAllWritersTrainSet_fold_2_again.txt

python3 -u train_htr_multiData_OOV_training.py >./logs3/OovAllWritersTrainSet_fold_1_again.txt

"""