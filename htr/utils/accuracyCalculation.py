import editdistance
import pandas as pd
# Assuming df is your DataFrame containing the columns: imgName, transcription, prediction

cer_total_errors = 0
cer_total_chars = 0
wer_total_errors = 0
wer_total_words = 0

#df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/ocrResultsshortSamplingFullCTCMyModel.csv") #ocrResults.csv")



#df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/allresults/syntheticTrainTestData_pt/ocrResults_syntheticTrainTestData17.csv")

# sftp://aniketag@fulla-login.hiof.no/cluster/datastore/aniketag/HTR-best-practices/allresults/syntheticTrainTestDataBothHead
df = pd.read_csv("/cluster/datastore/aniketag/HTR-best-practices/allresults/syntheticTrainTestDataBothHead/ocrResults_syntheticTrainTestDataBothHead9.csv")

print("\n\t shape:",df.shape)

exp1 = 0
exp2 = 0
acc = 0
acc2 = 0

for index, row in df.iterrows():
    
    try:
        transcr = row['transcription'].strip()
        pred = row['prediction'].strip()
    except Exception as e:
        #print("\n\t e:",e)
        pred = ""
        exp1+=1
        #continue
    #print("\n\t transcr =",transcr,"\t pred:",pred)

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
        exp2+=1
        pass
    
    if transcr==pred:
        acc+=1

    if transcr.lower()==pred.lower():
        acc2+=1

    

cer = cer_total_errors / cer_total_chars
wer = wer_total_errors / wer_total_words

print("Accuracy1: {:.2f}%".format(acc/index * 100))
print("Accuracy2: {:.2f}%".format(acc2/index * 100))


print("Character Error Rate (CER): {:.2f}%".format(cer * 100))
print("Word Error Rate (WER): {:.2f}%".format(wer * 100))

print("\n\t exp1:",exp1," \t exp2:",exp2)

"""

1.a)using original model htrBest.pt
         shape: (18436, 4)
Character Error Rate (CER): 12.65%  considering None 12.76%
Word Error Rate (WER): 27.95%       considering None 28.09%

1.b) htrBestFineTune.pt




2)2nd htrPreprocessingAgain.pt  training from scratch
Character Error Rate (CER): 8.64%
Word Error Rate (WER): 19.56%


3) by shortSampling (shortSamplingFullCTCMyModel_6steps.pt)
Character Error Rate (CER): 8.87%  considering None  8.90%
Word Error Rate (WER): 20.95%      considering None  20.98%

4) By adding synthetic test data and original IAM (shortSamplingFullCTCMyModel_6StepsWithGenTestDataAsTrain.pt)


         shape: (18436, 4)
Accuracy: 83.95%
Character Error Rate (CER): 7.25%
Word Error Rate (WER): 17.12%

         exp1: 3         exp2: 0

5) shortSamplingFullCTCMyModel_6StepsWithGenTestAndTrainDataAsTrain.pt 

By adding synthetic test data and original IAM and synthetic train Data


6) Achen split for train only resized IAM, test on diffusio split (htrOrgIam_64_256.txt) 

         Accuracy1: 83.64%       epoch: 0

         Accuracy2: 84.76%       epoch: 0
Character Error Rate (CER): 7.00%        epoch: 0
Word Error Rate (WER): 16.36%    epoch: 0

         exp1: 3         exp2: 0         epoch: 0




"""

"""

            torch.save(model.state_dict(), os.path.join(args.save_path,"models", "ckptHtrBestOnlyImageMSECTCMfromScratch.pt"))
            torch.save(ema_model.state_dict(), os.path.join(args.save_path,"models", "ema_ckptHtrBestOnlyImageMSECTCMfromScratch.pt"))
            torch.save(optimizer.state_dict(), os.path.join(args.save_path,"models", "optimCkptHtrBestOnlyImageMSECTCMfromScratch.pt"))   


"""