import cv2
import os
import pandas as pd

path = "/cluster/datastore/aniketag/allData/IAM//lineData.csv"

maxWidth = 0
maxHeight = 0

df = pd.read_csv(path)

# Calculate number of words in each text
df['num_words'] = df['text'].str.split().str.len()

# Get max number of words 
max_words = df['num_words'].max()

# Get min number of words
min_words = df['num_words'].min() 

# Get average number of words  
avg_words = df['num_words'].mean()

# Get median number of words
median_words = df['num_words'].median()

print(f"Max words: {max_words}")
print(f"Min words: {min_words}") 
print(f"Average words: {avg_words}")
print(f"Median words: {median_words}")



# Calculate number of characters in each text  
df['num_chars'] = df['text'].str.len()

# Get max number of characters
max_chars = df['num_chars'].max()

# Get min number of characters  
min_chars = df['num_chars'].min()

# Get average number of characters
avg_chars = df['num_chars'].mean() 

# Get median number of characters
median_chars = df['num_chars'].median()

print(f"Max characters: {max_chars}")
print(f"Min characters: {min_chars}")
print(f"Average characters: {avg_chars}")  
print(f"Median characters: {median_chars}")

import pandas as pd
import matplotlib.pyplot as plt

# Calculate character count
df['num_chars'] = df['text'].str.len()

# Create bins of size 10
bins = list(range(0, max(df['num_chars']), 10)) 

# Plot histogram
plt.hist(df['num_chars'], bins=bins)

# Add labels
plt.xlabel('Characters')
plt.ylabel('Count')

# Save figure
plt.savefig('./char_histogram.png')



"""
for nm in os.listdir(path):
    
    img = cv2.imread(path+nm)

    maxHeight = max(maxHeight,img.shape[0])
    maxWidth = max(maxWidth ,img.shape[1])
    
print("\n\t maxWidth:",maxWidth,maxHeight)
    
"""
