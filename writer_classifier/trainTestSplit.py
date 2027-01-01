
import pandas as pd
from sklearn.model_selection import train_test_split

# Path to CSV file
csv_path = './data/gan_iam_tr_va_gt.csv'

# Read CSV
df = pd.read_csv(csv_path)

# Get unique writer IDs
writer_ids = df['writer_id'].unique()

# Get IDs with single examples
single_ids = writer_ids[df['writer_id'].value_counts() == 1]
multiple_ids = writer_ids[df['writer_id'].value_counts() > 1]

print("\n\t single_ids:", single_ids, " multiple_ids =", len(multiple_ids))

# Split multiple IDs into train and test
train_ids, test_ids = train_test_split(multiple_ids, test_size=0.1, random_state=42)

# Ensure each single ID is included in the train set
train_ids = list(train_ids) + list(single_ids)

# Check for missing classes in train data
missing_classes = set(writer_ids) - set(train_ids)

# Filter dataframe
df_train = df[df['writer_id'].isin(train_ids)]
df_test = df[df['writer_id'].isin(test_ids)]

print("\n\t 1.df_train =", df_train.shape, "df_test =", df_test.shape)

# Append samples from missing classes to train data
missing_samples = []
for missing_class in missing_classes:
    samples = df[df['writer_id'] == missing_class].sample(n=1, random_state=42)
    missing_samples.append(samples)

# Concatenate missing samples to the train data
if missing_samples:
    df_train = pd.concat([df_train] + missing_samples)

print("\n\t 2.df_train =", df_train.shape, "df_test =", df_test.shape)

# Save splits
df_train.to_csv('./data/trainWrtClsForEmbd.csv', index=False)
df_test.to_csv('./data/testWrtClsForEmbd.csv', index=False)

# Get unique writer IDs in df_train and df_test
train_classes = df_train['writer_id'].unique()
test_classes = df_test['writer_id'].unique()

# Check if all test classes are present in train classes
missing_classes = set(test_classes) - set(train_classes)

if missing_classes:
    print("Not all test classes are present in train data.")
    print("Missing classes:", missing_classes)
else:
    print("All test classes are present in train data.")




"""
import pandas as pd
from sklearn.model_selection import train_test_split

# Path to CSV file
csv_path = './data/gan_iam_tr_va_gt.csv'

# Read CSV
df = pd.read_csv(csv_path)

# Get unique writer IDs
writer_ids = df['writer_id'].unique()

# Get IDs with single examples
single_ids = writer_ids[df['writer_id'].value_counts() == 1]
multiple_ids = writer_ids[df['writer_id'].value_counts() > 1]

print("\n\t single_ids:", single_ids, " multiple_ids =", len(multiple_ids))

# Split multiple IDs into train and test
train_ids, test_ids = train_test_split(multiple_ids, test_size=0.2, random_state=42)

# Ensure each single ID is included in the train set
train_ids = list(train_ids) + list(single_ids)

# Check for missing classes in train data
missing_classes = set(writer_ids) - set(train_ids)


# Filter dataframe
df_train = df[df['writer_id'].isin(train_ids)]
df_test = df[df['writer_id'].isin(test_ids)]

print("\n\t 1.df_train =", df_train.shape, "df_test =", df_test.shape)

# Append samples from missing classes to train data
for missing_class in missing_classes:
    samples = df[df['writer_id'] == missing_class].sample(n=1, random_state=42)
    df_train = df_train.append(samples)

print("\n\t 2.df_train =", df_train.shape, "df_test =", df_test.shape)



# Save splits
df_train.to_csv('train.csv', index=False)
df_test.to_csv('test.csv', index=False)

"""

"""
import pandas as pd 
from sklearn.model_selection import train_test_split

# Path to CSV file
csv_path = './data/gan_iam_tr_va_gt.csv'

# Read CSV
df = pd.read_csv(csv_path) 

# Get unique writer IDs
writer_ids = df['writer_id'].unique()  

# Get IDs with single examples
single_ids = writer_ids[df['writer_id'].value_counts() == 1]
multiple_ids = writer_ids[df['writer_id'].value_counts() > 1]

print("\n\t single_ids:",single_ids," multiple_ids =",len(multiple_ids))

# Split other IDs
#train_indexes, test_indexes = train_test_split(writer_ids.drop(single_ids))  

#train_indexes, test_indexes = train_test_split(writer_ids)  

train_indexes, test_indexes = train_test_split(writer_ids, test_size=0.2)


missing_indexes = set(test_indexes) - set(train_indexes)

print("\n\t missing len:",len(missing_indexes))

if missing_indexes:
  print(f"Indexes missing in train: {missing_indexes}")
else:
  print("All test indexes are present in train")


print("\n\t train_indexes:",len(train_indexes)," test_indexes:",len(test_indexes))

# Append single IDs to test  
#test_indexes = test_indexes.append(single_ids)

#train_indexes = train_indexes.append(single_ids)

# Filter dataframe
df_train = df[df['writer_id'].isin(train_indexes)]
df_test = df[df['writer_id'].isin(test_indexes)]

print("\n\t df_train =",df_train.shape,"df_test =",df_test.shape)

# Save splits
#df_train.to_csv('train.csv', index=False)
#df_test.to_csv('test.csv', index=False)
"""