import torch

# Set print options to display the full tensor without truncation
torch.set_printoptions(threshold=torch.inf)

# Load the saved correlation dictionary
corrDict = torch.load("./logs/corr_dict.pt")

# Print the correlation matrices for the first 10 steps only
for i, (step, corr_matrix) in enumerate(corrDict.items()):
    print(f"Correlation matrix at step {step}:\n{corr_matrix[0][:10]}\n")
