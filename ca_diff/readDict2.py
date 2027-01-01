
import pickle
import torch
from collections import defaultdict
import numpy as np 
# Specify the path to the saved pickle file
savePath = "/cluster/datastore/aniketag/allData/syntheticData/train/midFeatures.pkl"

# Load the dictionary from the pickle file
with open(savePath, 'rb') as f:
    midFeatures = pickle.load(f)

# Print a confirmation message
print("writerStyleDict successfully loaded")

# Optionally, print a preview of the content (e.g., first 5 keys)
print("Sample keys from the loaded dictionary:", list(midFeatures.keys())[:5])

print("\n\t total keys:",len(midFeatures.keys()))

# Create a dictionary with original image names as keys and extracted words as values
image_word_dict = {key: key.split('_')[-1].replace('.png', '') for key in midFeatures.keys()}

# Display a sample of the dictionary
print("Sample of the image-word dictionary:", dict(list(image_word_dict.items())[:5]))

# Create a dictionary where the key is the word and the value is a list of image names
word_image_dict = defaultdict(list)
for key in midFeatures.keys():
    word = key.split('_')[-1].replace('.png', '')
    word_image_dict[word].append(key)

# Convert defaultdict to a regular dictionary for display
word_image_dict = dict(word_image_dict)

# Display a sample of the dictionary (first 5 items)
print("Sample of the word-image dictionary:", dict(list(word_image_dict.items())[:5]))

allOfKeys = word_image_dict["of"]

# Extract the corresponding tensors from midFeatures
tensors_of = [midFeatures[key] for key in allOfKeys]
print("\n\t tensor dim:",tensors_of[0].shape," type:",type(tensors_of[0]))
# Convert tensors to numpy arrays if needed and reshape them for correlation analysis
tensors_of_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_of]
tensor_matrix = np.array(tensors_of_np)

# Compute the correlation matrix across tensors
correlation_matrix = np.corrcoef(tensor_matrix)

# Display the correlation matrix
print("1.Correlation matrix between tensors:")
print(correlation_matrix)

# Get all image names for the words "of", "are", and "the"
allOfKeys = word_image_dict["of"]
allAreKeys = word_image_dict.get("are", [])
allTheKeys = word_image_dict.get("the", [])

allMembersKeys = word_image_dict.get("Members", [])
allCabinetKeys = word_image_dict.get("Cabinet", [])


# Extract the corresponding tensors from midFeatures
tensors_of = [midFeatures[key] for key in allOfKeys]
tensors_are = [midFeatures[key] for key in allAreKeys]
tensors_the = [midFeatures[key] for key in allTheKeys]

tensors_members = [midFeatures[key] for key in allMembersKeys]
tensors_cabinet = [midFeatures[key] for key in allCabinetKeys]


# Convert tensors to numpy arrays, moving to CPU if needed
tensors_of_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_of]
tensors_are_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_are]
tensors_the_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_the]
tensors_members_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_members]
tensors_cabinet_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_cabinet]



# Create matrices for "are" and "the"
tensor_matrix_of = np.array(tensors_of_np)
tensor_matrix_are = np.array(tensors_are_np)
tensor_matrix_the = np.array(tensors_the_np)
tensor_matrix_members = np.array(tensors_members_np)
tensor_matrix_cabinet = np.array(tensors_cabinet_np)


# Compute the correlation matrices
correlation_of_are = np.corrcoef(tensor_matrix_of, tensor_matrix_are)[:len(tensor_matrix_of), len(tensor_matrix_of):]
correlation_of_the = np.corrcoef(tensor_matrix_of, tensor_matrix_the)[:len(tensor_matrix_of), len(tensor_matrix_of):]
correlation_of_members = np.corrcoef(tensor_matrix_of, tensor_matrix_members)[:len(tensor_matrix_of), len(tensor_matrix_of):]
correlation_of_cabinet = np.corrcoef(tensor_matrix_of, tensor_matrix_cabinet)[:len(tensor_matrix_of), len(tensor_matrix_of):]

# Display the correlation matrices
print("Correlation matrix between 'of' and 'are':")
print(correlation_of_are)

print("\nCorrelation matrix between 'of' and 'the':")
print(correlation_of_the)

print("\nCorrelation matrix between 'of' and 'Members':")
print(correlation_of_members)

print("\nCorrelation matrix between 'of' and 'Cabinet':")
print(correlation_of_cabinet)

# Function to compute correlations between all tensors for a given word
def compute_self_correlation(word):
    if word not in word_image_dict:
        print(f"No image names found for the word '{word}'")
        return None
    
    # Get all image names for the given word
    allKeys = word_image_dict[word]
    
    # Extract tensors and convert to numpy arrays
    tensors_word = [midFeatures[key] for key in allKeys]
    tensors_word_np = [tensor.cpu().numpy().flatten() if tensor.is_cuda else tensor.numpy().flatten() for tensor in tensors_word]
    
    # Create the tensor matrix and compute the correlation matrix
    tensor_matrix_word = np.array(tensors_word_np)
    correlation_matrix = np.corrcoef(tensor_matrix_word)
    
    return correlation_matrix

# Iterate over all words in the word_image_dict
for word, image_names in word_image_dict.items():
    if len(image_names) > 1:  # Only process words with multiple image names
        correlation_matrix = compute_self_correlation(word)
        print(f"\nCorrelation matrix between all image names for the word '{word}':")
        print(correlation_matrix)

