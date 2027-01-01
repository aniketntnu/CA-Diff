import argparse
import logging
import editdistance
import os
import numpy as np
import torch.cuda
import torch.nn as nn
from torch.utils.data import DataLoader,ConcatDataset
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
cudnn.benchmark = True


from utils.iam_datasetICDAR_variability import IAMDataset_before_icdar as IAMDataset,IAMDataset2

#from utils.iam_datasetICDAR import IAMDataset

#from utils.iam_dataset import IAMDataset


from configIcdar2025 import *

from models import HTRNet

from utils.auxilary_functions import affine_transformation

import torch.nn.functional as F

loadPrevPath = "" #"./temp_icpr_protocol_training.pt"

"""
logging.basicConfig(format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger('HTR-Experiment::train')
"""

# Specify the log file path
log_file_path = './logs/icdar2025/k_1.txt'

# Configure logging to log only to a file
logging.basicConfig(
    format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[
        logging.FileHandler(log_file_path, mode='a')  # Log only to file in append mode
    ]
)

# Get the logger
logger = logging.getLogger('HTR-Experiment::train')

# Example logging
logger.info("Training started.")
logger.error("An error occurred.")

logger.info('--- Running HTR Training ---')
# argument parsing

print("\n\t batch_size:",batch_size)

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
#parser.add_argument('--head_type', action='store', type=str, default='rnn')

parser.add_argument('--head_type', action='store', type=str, default='both')

parser.add_argument('--loadPrev', type=int, default=0)
parser.add_argument('--extraLoader',  type=int, default=1,help = "This mode is there to load more than one dataloader")

parser.add_argument('--loadPrevPath', type=str, default= loadPrevPath,help = "Path for loading and using oreviously trained models")
parser.add_argument('--removeNonAlpha', type=int, default=1,help ="Keep only alphabets") # diffFile

args = parser.parse_args()

print("\n\t args:",args)

gpu_id = args.gpu_id
logger.info('###########################################')

# prepare datset loader

logger.info('Loading dataset.')

if args.dataset == 'IAM':
    myDataset = IAMDataset
    dataset_folder = iamImageFolder #'/usr/share/datasets_ianos'
elif args.dataset == 'RIMES':
    myDataset = RimesDataset
    dataset_folder = '/usr/share/datasets_ianos'
else:
    raise NotImplementedError

aug_transforms = [lambda x: affine_transformation(x, s=.2)]

if args.dataset == 'IAM':

    if 1:
        train_set = myDataset(dataset_folder, 'train', level, fixed_size=fixed_size, transforms=aug_transforms)
        classes = train_set.character_classes
        print('# training lines ' + str(train_set.__len__()))

    test_set = myDataset(dataset_folder, 'test', level, fixed_size=fixed_size, transforms=None)
    print('# testing lines ' + str(test_set.__len__()))

    val_set = myDataset(dataset_folder, 'val', level, fixed_size=fixed_size, transforms=None)
    print('# validation lines ' + str(val_set.__len__()))


if args.extraLoader:
    
    setData = 3
    extraBasePath ="/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/z_wordStylist/"
    
    if 0:
        
        print("\n\t dataloader for synthetic batch extraTrainSet")
        
        #path1 = "/cluster/datastore/aniketag/allData/syntheticData/train/Mse_text_Phos_condi_FromScratch_shortSampling_diffWriter1/"
        
        #extraPath = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/styCrossAttentionTrain10Head/"
        
        extraPath = extraBasePath+"/set1/charIndex_0/" 
        filePath = "./data/variabilityGT/charIndex_0_1.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet1 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet1:",len(extraTranSet1))

        extraPath = extraBasePath+"/set1/charIndex_1/" 
        filePath = "./data/variabilityGT/charIndex_1_1.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet2 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet2:",len(extraTranSet2))

        extraPath = extraBasePath+"/set1/charIndex_2/" 
        filePath = "./data/variabilityGT/charIndex_2_1.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet3 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet3:",len(extraTranSet3))

    
    if 0:
        ##################################################################################

        extraPath = extraBasePath+"/set2/charIndex_1/" 
        filePath = "./data/variabilityGT/charIndex_1_2.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet11 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet11:",len(extraTranSet11))

        extraPath = extraBasePath+"/set2/charIndex_2/" 
        filePath = "./data/variabilityGT/charIndex_2_2.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet21 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet21:",len(extraTranSet21))

        extraPath = extraBasePath+"/set2/charIndex_3/" 
        filePath = "./data/variabilityGT/charIndex_3_2.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet31 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet31:",len(extraTranSet31))

        ####################################################################################

        ##################################################################################

    if 1:
        extraPath = extraBasePath+"/set3/charIndex_1/" 
        filePath = "./data/variabilityGT/charIndex_1_3.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet41 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet41:",len(extraTranSet41))

        extraPath = extraBasePath+"/set3/charIndex_2/" 
        filePath = "./data/variabilityGT/charIndex_2_3.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet51 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet51:",len(extraTranSet51))

        extraPath = extraBasePath+"/set3/charIndex_3/" 
        filePath = "./data/variabilityGT/charIndex_3_3.txt"
        print("\n\t folderPath:",extraPath)
        
        extraTranSet61 = IAMDataset2(extraPath, 'train',filePath, level, fixed_size=fixed_size, transforms=aug_transforms)

        print("\n\t extraTranSet61:",len(extraTranSet61))

        ####################################################################################

    if 1:
        #train_set = ConcatDataset([train_set,extraTranSet1])
        
        try:
            train_set = ConcatDataset([train_set,extraTranSet1,extraTranSet2,extraTranSet3,extraTranSet11,extraTranSet21,extraTranSet31,extraTranSet41,extraTranSet51,extraTranSet61])    
        except Exception as e:
            #train_set = ConcatDataset([train_set,extraTranSet1,extraTranSet2,extraTranSet3])    
            #train_set = ConcatDataset([train_set,extraTranSet11,extraTranSet21,extraTranSet31])    
            train_set = ConcatDataset([train_set,extraTranSet41,extraTranSet51,extraTranSet61])    

        print("\n\t Total training extra loader combined len:",len(train_set))

        #classes = train_set.character_classes
        print('# training lines ' + str(train_set.__len__()))

    else:
        #train_set = ConcatDataset([extraTranSet1])

        train_set = extraTranSet1

        classes = train_set.character_classes


classes = '_' + ''.join(classes)
classes = ' '+ ''.join(classes)
cdict = {c:i for i,c in enumerate(classes)}
icdict = {i:c for i,c in enumerate(classes)}

print("\n\t classes:",classes)
print("\n\t no of classes:",len(classes))
print("\n\t cdict:",cdict)


# augmentation using data sampler
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=8)
if val_set is not None:
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=8)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=8)

# load CNN
logger.info('Preparing Net...')

if args.head_layers > 0:
    head_cfg = (head_cfg[0], args.head_layers)

head_type = args.head_type

net = HTRNet(cnn_cfg, head_cfg, len(classes), head=head_type, flattening=flattening, stn=stn)
net.cuda(args.gpu_id)

if 0:#os.path.isfile(loadPrevPath) and args.loadPrev:
    
    #loadPrevPath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/model/icdar2025/bestWER_0.128023088023088_k_2.pt"
    
    loadPrevPath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/model/icdar2025/variability/variability.pt"

    net.load_state_dict(torch.load(loadPrevPath))

    print("Loading OCR model complete:",loadPrevPath)
else:
    print("training fraom scratch!!!")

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
        optimizer.zero_grad()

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
            #logger.info('Epoch %d, Iteration %d: %f', epoch, iter_idx+1, sum(closs)/len(closs))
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

    """
    if len(closs) > 0 :
        logger.info('Epoch %d, Iteration %d: %f', epoch, iter_idx+1, sum(closs)/len(closs))
    """     

# slow implementation
def test(bestWER,epoch, tset='test'):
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
    for (img, transcr,imgPath) in loader:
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

    """
    logger.info('CER at epoch %d: %f', epoch, cer)
    logger.info('WER at epoch %d: %f', epoch, wer)
    """
    
    
    if wer<bestWER:
        
        bestWER = min(bestWER,wer)
    
        saveFileName = "./model/icdar2025/variability/set"+str(setData)+"/bestWER_"+str(bestWER)+'.pt'
        logger.info('Saving net after  %s saveFileName:%s', saveFileName)

        torch.save(net.cpu().state_dict(), saveFileName)
    
    #logger.info('CER at epoch %s _ %d: %f',tset ,epoch, cer)
    #logger.info('WER at epoch %s_ %d: %f', tset,epoch, wer)

    logger.info(' CER at epoch %s _ %d: %f bestWER:%f',tset ,epoch, cer,bestWER)
    logger.info(' WER at epoch %s _ %d: %f  bestWER:%f', tset,epoch, wer,bestWER)


    net.train()


def test_both(bestWER,epoch, tset='test'):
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
    for (img, transcr,imgPath) in loader:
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

        if wer<bestWER:
            
            bestWER = min(bestWER,wer)
        
            #saveFileName = './model/icdar2025/SyntheticbestWER_'+str(bestWER)+'_.pt'
            #saveFileName = './model/icdar2025/variability/bestWER_'+str(bestWER)+'.pt'
            saveFileName = "./model/icdar2025/variability/set"+str(setData)+"/bestWER_"+str(bestWER)+'.pt'

            logger.info('Saving net after  %s saveFileName:', saveFileName)

            torch.save(net.cpu().state_dict(), saveFileName)
        
        #logger.info('CER at epoch %s _ %d: %f',tset ,epoch, cer)
        #logger.info('WER at epoch %s_ %d: %f', tset,epoch, wer)

        logger.info('%s CER at epoch %s _ %d: %f bestWER:%f',case,tset ,epoch, cer,bestWER)
        logger.info('%s WER at epoch %s _ %d: %f  bestWER:%f',case, tset,epoch, wer,bestWER)

        net.cuda(gpu_id)

    net.train()
    
    return bestWER

cnt = 1
logger.info('Training:')
#test(0)

bestWER = 0.14

for epoch in range(1, max_epochs + 1):

    with open("./flag/flag.txt") as f:
        flagValue = int(f.read())
    
    if flagValue==0:
        
        print("\n\t flag:",flagValue," terminating")
        exit()
    
    print("\n\t epoch:",epoch," flagValue=",flagValue)
    
    if 1:#epoch % 10 == 0 or epoch==1:
        if head_type=="both":
            if 0:#val_set is not None:
                test_both(epoch, 'val')
            bestWER = test_both(bestWER,epoch, 'test')
        else:
            if 0:#val_set is not None:
                test(epoch, 'val')
            bestWER = test(bestWER,epoch, 'test')

    try:
        train(epoch)
    except Exception as e:
        print("\n\t Exception in train epoch:",e)
        
        
    scheduler.step()

    if epoch % 10 == 0:
        
        #saveFileName = './model/icdar2025/variability/set1/variability.pt'
        saveFileName = "./model/icdar2025/variability/set"+str(setData)+"/bestWER_"+str(bestWER)+'.pt'

        logger.info('Saving net after %d epochs %s saveFileName:', epoch,saveFileName)

        torch.save(net.cpu().state_dict(), saveFileName)
        net.cuda(gpu_id)


    if 'cos' in args.scheduler:
        if epoch % restart_epochs == 0:
            parameters = list(net.parameters())
            optimizer = torch.optim.AdamW(parameters, nlr, weight_decay=0.00005)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, restart_epochs)
