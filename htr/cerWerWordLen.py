import pandas as pd

# Load the DataFrame from the specified CSV file
df = pd.read_csv('/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allresults/testResults/OovAllWritersTrainSet_5thFold.csv')
# 
# Initialize sums and counts for CER and WER in each category including a general category
sums_cer = {'<3': 0, '4-6': 0, '>6': 0, 'all': 0}
sums_wer = {'<3': 0, '4-6': 0, '>6': 0, 'all': 0}
counts = {'<3': 0, '4-6': 0, '>6': 0, 'all': 0}

# Define a function to categorize word lengths
def categorize_length(length):
    if length < 3:
        return '<3'
    elif length <= 6:
        return '4-6'
    else:
        return '>6'

# Iterate over each row to accumulate sums and counts
for index, row in df.iterrows():
    category = categorize_length(row['length'])
    sums_cer[category] += row['CER']
    sums_wer[category] += row['WER']
    counts[category] += 1
    
    # Add CER and WER to the overall category
    sums_cer['all'] += row['CER']
    sums_wer['all'] += row['WER']
    counts['all'] += 1


print("\n\t sums_cer:",sums_cer)
print("\n\t sums_wer:",sums_wer)
print("\n\t counts:",counts)



# Calculate averages
avg_cer = {k: (sums_cer[k] / counts[k]) if counts[k] else 0 for k in counts.keys()}
avg_wer = {k: (sums_wer[k] / counts[k]) if counts[k] else 0 for k in counts.keys()}

# Output the results
print("Average CER by word length:")
for category in avg_cer:
    print(f"{category}: {avg_cer[category]:.2f}")

print("\nAverage WER by word length:")
for category in avg_wer:
    print(f"{category}: {avg_wer[category]:.2f}")