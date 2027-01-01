import pandas as pd

# Load your CSV data into a DataFrame
df = pd.read_csv('/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allresults/testResults/nov_3_2_.csv')

# Function to find rows with consecutive duplicate characters in 'fullPred'
def find_rows_with_duplicates(df):
    duplicate_rows = []
    for index, row in df.iterrows():
        full_pred = eval(row['fullPred'])  # Convert string representation to list
        for i in range(1, len(full_pred)):
            if full_pred[i] == full_pred[i - 1]:  # Check for consecutive duplicates
                duplicate_rows.append((index, row['imgName']))
                break  # No need to continue checking this row if a duplicate is found
    return duplicate_rows

# Find rows with consecutive duplicate characters
rows_with_duplicates = find_rows_with_duplicates(df)

# Print the image names where duplicates are found
print("Rows with consecutive duplicates in 'fullPred':")
for index, img_name in rows_with_duplicates:
    print(f"Row {index}, Image Name: {img_name}")
