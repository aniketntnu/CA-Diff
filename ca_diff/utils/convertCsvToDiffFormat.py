import pandas as pd

# Load your CSV data into a DataFrame (if not already loaded)
new_df = pd.read_csv('/cluster/datastore/aniketag/newHTR/HTR-best-practices/allResults/IAM/results.csv')

# Format the 'Predicted_All' column
new_df['Formatted_Column'] = '0,' + new_df['imageName'] + ' ' + new_df['Predicted_All'].str.replace(" ", "")

# Remove double quotes around 'Formatted_Column'
new_df['Formatted_Column'] = new_df['Formatted_Column'].str.replace('"', '')

# Replace underscores (_) with spaces in 'Formatted_Column'
new_df['Formatted_Column'] = new_df['Formatted_Column'].str.replace('_', ' ')

# Select only the 'Formatted_Column'
new_df = new_df[['Formatted_Column']]

# Save the new DataFrame to a CSV file
new_df.to_csv('/cluster/datastore/aniketag/newHTR/HTR-best-practices/allResults/IAM/results_IAM_train.filter27', index=False)
