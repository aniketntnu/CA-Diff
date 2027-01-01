import pandas as pd

import pandas as pd

# File path
file_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDmGenData.txt"

# Read CSV with no automatic parsing
with open(file_path, 'r') as f:
    lines = f.readlines()

# Print a few lines to see raw data
print("Raw Lines:")
print(lines[:5])

# Load into pandas
#df = pd.read_csv(file_path, sep=',', header=None, names=["writer_id", "line_id", "text"], encoding='utf-8', engine='python')

#df = pd.read_csv(file_path, sep=',', header=None, names=["writer_id", "line_id", "text"], dtype=str, on_bad_lines="skip")

#df = pd.read_csv(file_path, sep=',', header=None, names=["writer_id", "line_id", "text"], dtype=str, quoting=csv.QUOTE_NONE, error_bad_lines=False)

"""
with open("your_file.csv", "r") as f:
    for i, line in enumerate(f.readlines()):
        print(f"Line {i+1}: {line.strip()}")
"""

import pandas as pd
import csv

with open(file_path, "r") as f:
    lines = [line.strip().split(",")[:3] for line in f.readlines()]  # Take only first 3 columns

df = pd.DataFrame(lines, columns=["writer_id", "line_id", "text"])
print(df)


# Check the first few rows
print("DataFrame Output:")
print(df.head())



exit()

# Use your original file path
file_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDmGenData.csv"

# Read the CSV file while preserving the full content
df = pd.read_csv(file_path, sep=',', header=None, names=["writer_id", "line_id", "text"], dtype=str)

# Ensure no changes occur during read
print(df.head())

with open(testFile, "r") as f:
    for i in range(5):
        print(f.readline())


"""
for index, row in df.iterrows():
    print(f"Line {index}: {row['line_id']}")
"""

