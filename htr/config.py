
#classes = '_!"#&\'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz '

# /cluster/datastore/aniketag/newWordStylist/WordStylist$ python3 regenerateFromtrain3.py &>./icdarLogs/delMe.txt

#cdict = {c:i for i,c in enumerate(classes)}
#icdict = {i:c for i,c in enumerate(classes)}

k = 1
cnn_cfg = [(2, 64), 'M', (4, 128), 'M', (4, 256)]

head_cfg = (256, 3)  # (hidden , num_layers)

#head_type = 'rnn'

flattening='maxpool'
#flattening='concat'

stn=False

max_epochs = 15000

#batch_size = 20
#level = "line"
#fixed_size = (4 * 32, 4 * 256)

batch_size = 128
level = "word"

fixed_size = (1 * 64, 256)

save_path = './saved_models/'
load_code = None

#preProcessedImagesFolder = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"

#preProcessedImagesFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhos_onlyWordTrain/"

#preProcessedImagesFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhos_onlyWordTrain_ShortSampling/"

#preProcessedImagesFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icpr/4head_1res_IamOfficialSplit_textPhos_onlyWordTrain/"


iamImageFolder= "/cluster/datastore/aniketag/allData/Htr/words/"

#loadPrevPath = "./temp_icpr_protocol_training.pt"

#loadPrevPath ="./temp_AllData.pt"

#loadPrevPath = "./temp__again_originalIAMSizeAndSplitRnnHead.pt"

#loadPrevPath = "temp_again_originalIAMSizeAndSplitBothHead.pt"

#loadPrevPath = "temp.pt"

#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/IAM/realAachen_iam_split_21sep/temp.pt"
"""
1.
	 Accuracy1: 82.49%  	 epoch: 0

	 Accuracy2: 83.56%  	 epoch: 0
Character Error Rate (CER): 8.26%  	 epoch: 0
Word Error Rate (WER): 17.51%  	 epoch: 0

	 exp1: 0  	 exp2: 0  	 epoch: 0

"""

#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/IAM/Mse_text_Phos_condi_FromScratch_FullSampling_sameWriter_shortSampling_diffWriter1_2_3_4/temp.pt"
"""
	 Accuracy1: 69.82%  	 epoch: 0

	 Accuracy2: 70.75%  	 epoch: 0
Character Error Rate (CER): 13.45%  	 epoch: 0
Word Error Rate (WER): 30.18%  	 epoch: 0

"""
#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/IAM/realAachen_iam_AndSynthetic_Mse_text_Phos_condi_FromScratch/temp_0.1287.pt"
"""
	 Accuracy1: 84.75%  	 epoch: 0

	 Accuracy2: 85.84%  	 epoch: 0
Character Error Rate (CER): 7.37%  	 epoch: 0
Word Error Rate (WER): 15.26%  	 epoch: 0

	 exp1: 0  	 exp2: 0  	 epoch: 0



"""

#loadPrevPath = "/cluster/datastore/aniketag/allData/Htr/model/IAM/realAachen_iam_AndSynthetic_Mse_text_Phos_condi_HtrSTN_FromScratch/temp.pt"
"""
	 Accuracy1: 85.79%  	 epoch: 0

	 Accuracy2: 86.83%  	 epoch: 0
Character Error Rate (CER): 6.71%  	 epoch: 0
Word Error Rate (WER): 14.21%  	 epoch: 0

"""

#loadPrevPath = "./model/temp_icpr_again_originalIAMSizeAndSplitBothHead_removeNonAlph1a._rnn.pt"

"""
	 Accuracy1: 81.89%  	 epoch: 0

	 Accuracy2: 83.07%  	 epoch: 0
Character Error Rate (CER): 8.39%  	 epoch: 0
Word Error Rate (WER): 18.12%  	 epoch: 0

"""
