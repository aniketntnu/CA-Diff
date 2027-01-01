import pandas as pd
import os

"""
    This code creates a ground truth file from a folder containing images,
    filtering records to include only those where the extracted text matches
    the ground truth from the provided CSV file.
    It also counts and reports the number of matched and discarded words.
"""

# Load the ground truth dataset (words.csv)
words_csv_path = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/utils/words.csv"
df = pd.read_csv(words_csv_path)

# Extract only relevant columns
df = df[["word_id", "text"]]  # Ensure correct column selection

print("\n\t df.head() =", df.head())

# Define parameters
setIndx = 3
folderPath = f"/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/z_wordStylist/set{setIndx}/"
fileDumpPath = os.path.join(folderPath, "GT")

# Create the output directory if it does not exist
os.makedirs(fileDumpPath, exist_ok=True)

# List of character index folders
folders = ["charIndex_0", "charIndex_1", "charIndex_2", "charIndex_3"]

#folders = ["charIndex_0"]


# Process each character index folder
for charIndex in range(len(folders)):
    
    if charIndex == 0:
        continue
    
    char_folder = os.path.join(folderPath, folders[charIndex])
    allImages = os.listdir(char_folder)

    print("\n\t Processing images from:", char_folder)
    print("\n\t Sample images:", allImages[:1])

    output_file = os.path.join(fileDumpPath, f"charIndex_{charIndex}_{setIndx}.txt")

    matched_count = 0  # Counter for matched words
    discarded_count = 0  # Counter for discarded words

    with open(output_file, "w") as f:
        for indx,imageName in enumerate(allImages):
            
            """
            if indx == 10:
                break
            """
            if not imageName.endswith(".png"):
                continue

            # Extract text from filename
            extracted_text = imageName.split("__")[-1].split(".png")[0].replace("_" + str(1), "")

            # Extract writer ID
            writerID = imageName.split("_")[1]

            # Extract base image name
            basename = imageName.split("_")[0]

            # Find the ground truth text in the dataset
            matched_row = df[df["word_id"] == basename]

            #print("\n\t basename:", basename," extracted_text:", extracted_text)
            
        
            if not matched_row.empty:
                ground_truth_text = matched_row.iloc[0]["text"]

                # Only write the record if extracted text matches ground truth
                if extracted_text == ground_truth_text:
                    #print("\n\t ground_truth_text:", ground_truth_text)

                    imageName_without_extension = imageName.split(".png")[0]
                    #print(f"{writerID},{imageName_without_extension} {extracted_text}\n")
                    
                    f.write(f"{writerID},{imageName_without_extension} {extracted_text}\n")
                    matched_count += 1
                    
                    if indx % 1000 == 0:
                        # **Force writing to disk**
                        f.flush()
                        os.fsync(f.fileno())
                                            
                else:
                    discarded_count += 1
        
    print(f"GT file created for charIndex: {charIndex}, set: {setIndx} at {output_file}")
    print(f"\tMatched words: {matched_count}")
    print(f"\tDiscarded words: {discarded_count}")
