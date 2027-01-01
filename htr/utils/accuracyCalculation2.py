import numpy as np
import editdistance
import pandas as pd

from skimage.transform import resize
import cv2
import math

def accuracyCalculations(filePath,epoch):
    
    # Assuming df is your DataFrame containing the columns: imgName, transcription, prediction

    cer_total_errors = 0
    cer_total_chars = 0
    wer_total_errors = 0
    wer_total_words = 0

    #df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/ocrResultsshortSamplingFullCTCMyModel.csv") #ocrResults.csv")
    #df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/allresults/syntheticTrainTestData_pt/ocrResults_syntheticTrainTestData17.csv")

    df = pd.read_csv(filePath)

    print("\n\t shape:",df.shape)

    exp1 = 0
    exp2 = 0
    acc = 0
    acc2 = 0
    rowCount = 0

    for index, row in df.iterrows():
        
        try:
            transcr = row['transcription'].strip()

            pred = row['prediction']
            
            if isinstance(pred, float):
                pred = ""
            
            """
            if math.isnan(row['prediction']):
                pred = ""
            """
            

            pred = pred.strip()#row['prediction'].strip()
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
        except Exception as e:
            print("\n\t e1:",e)

            exp2+=1
            pass
        
        if transcr==pred:

            acc+=1

        if transcr.lower()==pred.lower():
            acc2+=1

        rowCount+=1
        

    cer = cer_total_errors / cer_total_chars
    wer = wer_total_errors / wer_total_words

    print("\n\t Accuracy1: {:.2f}%".format(acc/index * 100)," \t epoch:",epoch," index:",index)
    print("\n\t Accuracy11: {:.2f}%".format(acc/(rowCount-exp1) * 100)," \t epoch:",epoch," rowCount-exp1:",rowCount-exp1,"\t acc:",acc)

    print("\n\t Accuracy2: {:.2f}%".format(acc2/index * 100)," \t epoch:",epoch)


    print("Character Error Rate (CER): {:.2f}%".format(cer * 100)," \t epoch:",epoch)
    print("Word Error Rate (WER): {:.2f}%".format(wer * 100)," \t epoch:",epoch)

    print("\n\t exp1:",exp1," \t exp2:",exp2," \t epoch:",epoch)


accuracyCalculations("/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allresults/testResults/results_icpr.csv",0)
