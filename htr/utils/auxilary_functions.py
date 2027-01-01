import numpy as np
import editdistance
import pandas as pd
import logging
from skimage.transform import resize
import cv2
import math
from PIL import Image
import torch
import logging
logging.basicConfig(
    format='[%(asctime)s, %(levelname)s, %(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[

        logging.FileHandler('./logs/htr_test2.log'),  # Add a FileHandler
        logging.StreamHandler()  # Add a StreamHandler for console output
    ]
)
logger = logging.getLogger('HTR-Experiment::train')

def accuracyCalculations(df,filePath,epoch):
    
    # Assuming df is your DataFrame containing the columns: imgName, transcription, prediction

    cer_total_errors = 0
    cer_total_chars = 0
    wer_total_errors = 0
    wer_total_words = 0

    #df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/ocrResultsshortSamplingFullCTCMyModel.csv") #ocrResults.csv")
    #df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/allresults/syntheticTrainTestData_pt/ocrResults_syntheticTrainTestData17.csv")

    #df = pd.read_csv(filePath)

    print("\n\t shape:",df.shape)
    logger.info("\n\t shape:%s",df.shape)
    exp1 = 0
    exp2 = 0
    acc = 0
    acc2 = 0
    rowCount = 0

    delCount = 0
    delExpCount = 0



    for index, row in df.iterrows():
        
        imgPath = row["imgName"]
        
        try:
            transcr = row['transcription'].strip()
            
            """
            if math.isnan(row['prediction']):
                pred = ""
            """
            pred = row['prediction']
            
            if pred.isspace() or pred == '':
                pred = ""

            pred = row['prediction'].strip()
            pred = pred.replace(" ","")
        except Exception as e:

            print("\n\t e1:",e,"\n prediction:",row['prediction']," transcr:",transcr)
            print("\n\t is nan:",row['prediction'].isspace())
            
            if row['prediction'].isspace():
                pred = ""

            exp1+=1
            #continue
        #print("\n\t transcr =",transcr,"\t pred:",pred)

        if len(transcr) == 0:
            continue

        try:    
            cer_errors = editdistance.eval(pred, transcr)
            cer_chars = len(transcr)
            
            wer_errors = editdistance.eval(pred.split(' '), transcr.split(' '))
            wer_words = len(transcr.split(' '))
            
            cer_total_errors += cer_errors
            cer_total_chars += cer_chars
            wer_total_errors += wer_errors
            wer_total_words += wer_words
            
            df.loc[index,"CER"] = cer_errors
            df.loc[index,"WER"] = wer_errors
            
            
        except Exception as e:
            print("\n\t e1:",e)

            exp2+=1
            pass
        
        if transcr==pred:

            acc+=1

        if transcr.lower()==pred.lower():
            acc2+=1
        else:
            pass
            """
            try:
                os.remove(imgPath)
                delCount+=1
            except Exception as e:
                delExpCount+=1
            """
        rowCount+=1
        

    cer = cer_total_errors / cer_total_chars
    wer = wer_total_errors / wer_total_words

    print("\n\t Accuracy1: {:.2f}%".format(acc/index * 100)," \t epoch:",epoch," index:",index)
    print("\n\t Accuracy11: {:.2f}%".format(acc/(rowCount-exp1) * 100)," \t epoch:",epoch," rowCount-exp1:",rowCount-exp1,"\t acc:",acc)

    print("\n\t Accuracy2: {:.2f}%".format(acc2/index * 100)," \t epoch:",epoch)


    print("Character Error Rate (CER): {:.2f}%".format(cer * 100)," \t epoch:",epoch)
    print("Word Error Rate (WER): {:.2f}%".format(wer * 100)," \t epoch:",epoch)

    print("\n\t exp1:",exp1," \t exp2:",exp2," \t epoch:",epoch)

    print("\n\t delCount:",delCount," delExpCount:",delExpCount)

    df.to_csv(filePath)


def affine_transformation(img, m=1.0, s=.2, border_value=None):
    h, w = img.shape[0], img.shape[1]
    src_point = np.float32([[w / 2.0, h / 3.0],
                            [2 * w / 3.0, 2 * h / 3.0],
                            [w / 3.0, 2 * h / 3.0]])
    random_shift = m + np.random.uniform(-1.0, 1.0, size=(3,2)) * s
    dst_point = src_point * random_shift.astype(np.float32)
    transform = cv2.getAffineTransform(src_point, dst_point)
    if border_value is None:
        border_value = np.median(img)
    warped_img = cv2.warpAffine(img, transform, dsize=(w, h), borderValue=float(border_value))
    return warped_img

def image_resize(img, height=None, width=None):

    if height is not None and width is None:
        scale = float(height) / float(img.shape[0])
        width = int(scale*img.shape[1])

    if width is not None and height is None:
        scale = float(width) / float(img.shape[1])
        height = int(scale*img.shape[0])

    img = resize(image=img, output_shape=(height, width)).astype(np.float32)
    
    #if height >=2 and width>=2:
    
    #print("\n\t 1.height:",height,"\t width:",width)
    #img = resize(image=img, output_shape=(height, width)).astype(np.float32)

    return img


def centered(word_img, tsize, centering=(.5, .5), border_value=None):

    height = tsize[0]
    width = tsize[1]

    xs, ys, xe, ye = 0, 0, width, height
    diff_h = height-word_img.shape[0]
    if diff_h >= 0:
        pv = int(centering[0] * diff_h)
        padh = (pv, diff_h-pv)
    else:
        diff_h = abs(diff_h)
        ys, ye = diff_h/2, word_img.shape[0] - (diff_h - diff_h/2)
        padh = (0, 0)
    diff_w = width - word_img.shape[1]
    if diff_w >= 0:
        pv = int(centering[1] * diff_w)
        padw = (pv, diff_w - pv)
    else:
        diff_w = abs(diff_w)
        xs, xe = diff_w / 2, word_img.shape[1] - (diff_w - diff_w / 2)
        padw = (0, 0)

    if border_value is None:
        border_value = np.median(word_img)
    
    if word_img.ndim == 3:
        word_img = word_img[:,:,0]
    """ 
    if word_img.ndim == 3:
        word_img = cv2.cvtColor(word_img, cv2.COLOR_RGB2GRAY)
    """
    word_img = np.pad(word_img[ys:ye, xs:xe], (padh, padw), 'constant', constant_values=border_value)
    return word_img


def viewImage(image,i,savePathForImg,transcr):
    
    if transcr:
        saveName = savePathForImg+str(i)+"_"+transcr+"_.png"
    else:
        saveName = savePathForImg
        
    if type(image) == torch.Tensor:
    
        #print("\n\t 1")
        image = image.squeeze()
        #print("\n\t view image torch =",image.shape," i:",i)
        
        image = image.cpu().detach().numpy()
        #Image.fromarray(np.uint8(image*255.)).save("./temp/"+str(i)+".png")
        # savePathForImg
        Image.fromarray(np.uint8(image*255.)).save(saveName)
        
    elif type(image) == np.ndarray:
        #np.save("./temp/"+str(i)+"_np_.png", image)

        #print("\n\t 2")

        image = (image - image.min()) / (image.max() - image.min())
        image = (image * 255).astype(np.uint8)

        cv2.imwrite(saveName,image)

        #                img = 1 - img.astype(np.float32) / 255.0
