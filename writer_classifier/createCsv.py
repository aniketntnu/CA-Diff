import pandas as pd

def readFile(filePath):
    gt = []    
    imageNames = dict()
    
    print("\n\t Loading file:", filePath)
    with open(filePath, 'r') as txt_file:
        for line in txt_file:
            parts = line.strip().split(',')
            
            if len(parts) == 2:  # Ensure the line has two parts
                writer_id = parts[0]
                image_info = parts[1].split(' ')
                
                if len(image_info) == 2:  # Ensure the image info has two parts
                    image_name = image_info[0]
                    image_word = image_info[1]

                    imageNames[image_name + ".png"] = image_word
                    gt.append((writer_id, image_name))
    
    return gt               

# Define file paths
filePath = "/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/data/oneDmGtAll.txt"
output_csv = "/cluster/datastore/aniketag/writerClassification/writer-identification/data/styDiff_oneDmGtAll.csv"

# Read ground truth data
gt = readFile(filePath) 

# Convert to a DataFrame and save to CSV
df = pd.DataFrame(gt, columns=["writer_id", "line_id"])
df.to_csv(output_csv, index=False)


print(f"\n\t CSV file saved at: {output_csv}")
#print("\n\t Sample Data:\n", df.head())
df= pd.read_csv(output_csv)
print("\n\t Sample Data:\n", df.shape)