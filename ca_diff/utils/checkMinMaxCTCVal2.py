import csv
import re

txt_file = "/cluster/datastore/aniketag/WordStylist/authorPlusHtrBestFineTuneOnlyCTCnoMSE.txt"#'/cluster/datastore/aniketag/WordStylist/27Aug.txt"#17Aug_partaiCTC.txt' #19_1_aug.txt'
csv_file = "./authorPlusHtrBestFineTuneOnlyCTCnoMSE.csv" #'./allCTCLoss.csv'
#csv_summary_file = "./epochLossSummarypartialCTCLoss.csv" #'./epochLossSummary.csv'

# Define the target fields
target_fields = [ "epoch","batch", "totalLoss", "CTS loss_val","correctCount"]

# Initialize variables to store the extracted information
current_epoch = None
current_batch = None
cts_loss_val = None
loss = None

# Open a CSV file for writing
with open(csv_file, 'w', newline='') as csvfile:
    # Create a CSV writer
    csvwriter = csv.writer(csvfile)
    
    # Write the header row
    csvwriter.writerow(target_fields)
    
    # Read the text file
    
    #  batch: 100 	 epoch: 166  	 totalLoss: tensor(3.0258, device='cuda:1', grad_fn=<AddBackward0>) 	 ctcLossNow: 2.988128900527954  	 correctCount: 257

    
    with open(txt_file, 'r') as file:
        for lineNo,line in enumerate(file):
            line = line.strip()
            
            # Check for epoch and batch information
            if "batch:" in line and "epoch:" in line and "totalLoss" in line and "ctcLossNow" in line and "correctCount" in line :
                parts = line.split()
                #current_batch = int(parts[1])
                #current_epoch = int(parts[3])

                #print("\n\t line:",parts)
                #print("\n\t parts:",parts[3],parts[1], parts[5].split("tensor(")[-1],parts[9] ,parts[-1])
                
                totLoss = parts[5].split("tensor(")[-1]
                
                csvwriter.writerow([ parts[3],parts[1], totLoss,parts[9] ,parts[-1]])

                
            """            
            # Check for CTS loss value
            if line.startswith("CTS loss_val =") and current_epoch is not None and current_batch is not None:
                cts_loss_val = float(line.split("=")[1].strip())
                
            # Check for loss value
            if line.startswith("Total loss =") and current_epoch is not None and current_batch is not None:
                loss = float(line.split("=")[1].strip())
                
                # Calculate MSE
                mse = loss - cts_loss_val
                
                # Write the extracted information to the CSV file
                csvwriter.writerow([current_batch, current_epoch, cts_loss_val, loss, mse])
                
                # Reset variables
                current_batch = None
                cts_loss_val = None
                loss = None
            """
exit()

import csv
import matplotlib.pyplot as plt
from collections import defaultdict

# Read the CSV file and organize data by epoch
data_by_epoch = defaultdict(list)

with open(csv_file, 'r') as csvfile:
    csvreader = csv.DictReader(csvfile)
    for row in csvreader:
        epoch = int(row['epoch'])
        loss = float(row['CTS loss_val'])
        data_by_epoch[epoch].append(loss)

# Calculate the min and max losses per epoch
min_losses = [min(losses) for epoch, losses in data_by_epoch.items()]
max_losses = [max(losses) for epoch, losses in data_by_epoch.items()]
avg_losses = [sum(losses) / len(losses) for epoch, losses in data_by_epoch.items()]

print("\n\t min Loss in all epochs:",min(min_losses))
print("\n\t max_losses in all epochs:",min(max_losses))

data_by_epoch_mse = defaultdict(list)

with open(csv_file, 'r') as csvfile:
    csvreader = csv.DictReader(csvfile)
    for row in csvreader:
        epoch = int(row['epoch'])
        mse = float(row['mse'])
        data_by_epoch_mse[epoch].append(mse)


# Calculate the min, max, and average MSE losses per epoch
min_mse_losses = [min(losses) for epoch, losses in data_by_epoch_mse.items()]
max_mse_losses = [max(losses) for epoch, losses in data_by_epoch_mse.items()]
avg_mse_losses = [sum(losses) / len(losses) for epoch, losses in data_by_epoch_mse.items()]


epochs = list(data_by_epoch.keys())
plt.figure(figsize=(10, 6))
plt.plot(epochs, min_losses, label='Min Loss')
plt.plot(epochs, max_losses, label='Max Loss')
plt.plot(epochs, avg_losses, label='Average Loss')
plt.plot(epochs, min_mse_losses, label='Min MSE Loss')  # Add this line
plt.plot(epochs, max_mse_losses, label='Max MSE Loss')  # Add this line
plt.plot(epochs, avg_mse_losses, label='Average MSE Loss')  # Add this line

# Add labels and title
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Epoch-wise Min, Max, and Average Loss')
plt.legend()

# Modify the y-axis tick labels
#y_ticks = [i / 1 for i in range(100)]  # Values from 0 to 1 in increments of 0.1
#y_tick_labels = [f'{val:.1f}' for val in y_ticks]
#plt.yticks(y_ticks, y_tick_labels)


# plt.savefig('epoch_loss_plot using Partial CTC loss in each epoch.png')# 

plt.savefig('27_AugParallel.png')