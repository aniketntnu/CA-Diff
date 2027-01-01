

import os
import xml.etree.ElementTree as ET
import pandas as pd


baseFolder = "/cluster/datastore/aniketag/allData/IAM/xml/"


xml_dir = baseFolder #'path/to/xml_files'

data = []
for indx,xml_file in enumerate(os.listdir(xml_dir)):
    if not xml_file.endswith('.xml'):
        continue

    xml_path = os.path.join(xml_dir, xml_file)
    root = ET.parse(xml_path).getroot()


    xml_name = root.attrib['id']
    writer_id = root.attrib['writer-id']


    image_name = root.attrib['id']
    
    for line in root.iter('line'):
        for word in line.iter('word'):
            word_id = word.attrib['id']
            word_text = word.attrib['text']
            data.append({'xml_file': xml_file, 
                         'writer_id': writer_id,
                         'image': root.attrib['id'],
                         'word_id': word_id,
                         'text': word_text})
            
    if indx%10==0 or indx ==1:
        df = pd.DataFrame(data)
        df.to_csv(baseFolder+'output.csv', index=False)

df = pd.DataFrame(data)
#print(df)

# save to CSV
df.to_csv('./utils/output.csv', index=False)

"""


import os
import xml.etree.ElementTree as ET
import pandas as pd

base_folder = "/cluster/datastore/aniketag/allData/IAM/xml/"

data = []

for filename in os.listdir(base_folder):

    if not filename.endswith('.xml'):
        continue
    
    xml_path = os.path.join(base_folder, filename)

    tree = ET.parse(xml_path)
    root = tree.getroot()
        
    xml_name = root.attrib['id']
    writer_id = root.attrib['writer-id']
        
    for line in root.iter('line'):

        for word in line.iter('word'):
            
            word_id = word.attrib['id'] 
            word_text = word.attrib['text']
                
            data.append({'xml_file': filename,
                        'xml_name': xml_name,
                        'writer_id': writer_id,
                        'word_id': word_id,
                        'text': word_text})
                

df = pd.DataFrame(data)   
df.to_csv('./utils/output.csv', index=False, mode='a')

"""
















