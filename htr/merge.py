import pandas as pd

basePath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/allresults/testResults/"
# Load the CSV files
df1 = pd.read_csv(basePath + 'nov_3_2_training.csv')
df2 = pd.read_csv(basePath + 'nov_3_2_testing.csv')
df3 = pd.read_csv(basePath + 'nov_3_2_validation.csv')

print("Shapes before merging:", df1.shape, df2.shape, df3.shape)

# Append rows from the dataframes
merged_df = pd.concat([df1, df2, df3], axis=0)

# Save the merged dataframe to a new CSV file
merged_df.to_csv(basePath + 'merged_nov.csv', index=False)

print("Merged DataFrame shape:", merged_df.shape)
print("CSV files merged row-wise and saved as 'merged_nov.csv'")

# Print head of the merged dataframe for verification
print("merged_df.head():\n", merged_df.head(3))
