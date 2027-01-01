import os
import xml.etree.ElementTree as ET
import json
import csv

# Path to XML files
xml_path = '/cluster/datastore/aniketag/allData/IAM/xml/' 

data = []

for filename in os.listdir(xml_path):

  if filename.endswith(".xml"):

    # Parse each XML file
    tree = ET.parse(os.path.join(xml_path, filename))
    root = tree.getroot()

    # Extract data
    writer_id = root.get('writer-id')

    for line in root.findall('./handwritten-part/line'):

      line_data = {}
      line_id = line.get('id') 
      text = line.get('text')

      line_data['writer_id'] = writer_id
      line_data['filename'] = filename 
      line_data['id'] = line_id
      line_data['text'] = text

      data.append(line_data)

# Save to a CSV 
headers = data[0].keys()
with open('/cluster/datastore/aniketag/allData/IAM//lineData.csv','w') as f:
  dw = csv.DictWriter(f, headers)
  dw.writeheader()
  dw.writerows(data)