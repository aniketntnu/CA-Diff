import pandas as pd
import os

df = pd.read_csv("//cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDm/styDiff_oneDmGtAll.csv")  

print("\n\t Sample Data:\n", df.shape)

df["line_id"] = df["line_id"].str.split("_").str[0]

print("\n\t Sample Data:\n", df.head())

df.to_csv("/cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDm/oneDmGT.csv", index=False)

exit()
labelfolderTrain = "/cluster/datastore/aniketag/allData/wordStylist/allCrops_preprocess/"
allLabels = os.listdir(labelfolderTrain)
present,absent = 0,0
for row in df.iterrows():
    imgName = row[1]["line_id"]+".png"
    if imgName not in allLabels:
        #print("\n\t imgName:",imgName)
        absent+=1
        break
    else:
        present+=1

print("\n\t present:",present," absent:",absent)

if 0:
    # Load CSV

    df = pd.read_csv("/cluster/datastore/aniketag/writerClassification/writer-identification/data/styDiff_oneDmGtAll.csv")  # Replace with your actual file path

    # Split 'line_id' on '_' and keep the first part
    df["line_id"] = df["line_id"].str.split("_").str[0]

    imageFolder = "/cluster/datastore/aniketag/allData/syntheticData/train/icdar2025/IAM/variableDataGeneration/oneDmSynthetic/"

    # List to store new CSV data
    csv_data = []

    # Extract base name from the image file and find writer ID
    for indx, imageName in enumerate(os.listdir(imageFolder)):
        
        
        base_name = imageName.split(".")[0].split("_")[0]  # Extract base name
        
        # Find the writer_id corresponding to this base name
        writer_id = df.loc[df["line_id"] == base_name, "writer_id"].values
        
        if len(writer_id) > 0:
            csv_data.append([writer_id[0],imageName ])  # Store Image name and Writer ID
        else:
            csv_data.append([ "Unknown",imageName])  # If no match found, assign "Unknown"
            
        if indx%1000 == 0:
            print("\n\t indx:",indx," ",len(csv_data))

    # Create a DataFrame from the extracted data
    new_df = pd.DataFrame(csv_data, columns=["image_name", "writer_id"])

    # Save the new CSV file
    output_csv_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/oneDmAuthorGt.csv"
    new_df.to_csv(output_csv_path, index=False)

    print(f"\n✅ New CSV file saved: {output_csv_path}")

    df = pd.read_csv(output_csv_path)
    print("\n\t Sample Data:\n", df.shape)
