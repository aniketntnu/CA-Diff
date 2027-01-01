import torch.nn as nn
import timm
import os
import torch
import torchvision.models as models

os.environ["HF_HOME"] = "/cluster/datastore/aniketag/allData/pytrochWeights/"



class mobilenet_v2(nn.Module):
    """
    Encode images to a fixed size vector
    """

    def __init__(
        self, model_name='resnet50', num_classes=0, pretrained=True, trainable=True
    ):
        super().__init__()
        
        #self.model = models.resnet50(pretrained=False)
        self.model = models.mobilenet_v2(pretrained=False)

        #weights_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/model/model.safetensors"
        #weights_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/model/resnet50-0676ba61.pth"

        weights_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/model/mobilenet_v2-b0353104.pth"
        # Load weights from the safetensors file if provided
        if 0:#weights_path:
                
            state_dict = torch.load(weights_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
            #self.resnet50.load_state_dict(state_dict)
       
            self.model.load_state_dict(state_dict)
            print("\n\t pretrained weights loaded successfully from ",weights_path)        
    
        for p in self.model.parameters():
            p.requires_grad = trainable
            

        # Take only up to the layer producing 320 channels (index 17)
        # mobileNetV2.features = Sequential(0..18), 17 -> 320-channels
        self.features_until_320 = nn.Sequential(*list(self.model.features.children())[:18])

        # Freeze if required
        for p in self.features_until_320.parameters():
            p.requires_grad = trainable
            
            
        self.final_layer = nn.Linear(1000, num_classes)
         
    def forward(self, x):
        
        #print("\n\t 1.x.shape:",x.shape)
        
        if 0:#x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)  # Repeat the 1 channel to create 3 channels
        
        #print("\n\t 2.x.shape:",x.shape)
    
        feat320 = self.features_until_320(x)   # feature map at conv2d-151 block

        #x = self.model(x)
        #intermediate_output = x.clone()
        #x = self.final_layer(x)
        
        feat320 = feat320.squeeze(1)  # Remove any singleton dimensions
        
        #print("\n\t 0.feat320.shape before flattening:", feat320.shape)
        
        feat320 = feat320.view(feat320.size(0),feat320.size(1), -1)  # Flatten the feature map
        feat320 = feat320.squeeze(0)  # Remove any singleton dimensions

        
        #print("\n\t 1.feat320.shape before flattening:", feat320.shape)

        
        return feat320  

class ImageEncoder1(nn.Module):
    """
    Encode images to a fixed size vector
    """

    def __init__(
        self, model_name='resnet50', num_classes=0, pretrained=True, trainable=True
    ):
        super().__init__()
        self.model = timm.create_model(
            model_name, pretrained, num_classes=num_classes, global_pool="max"
        )
        #weights_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/model/mobilenet_v2-b0353104.pth"
        #self.model.load_state_dict(torch.load(weights_path))
        #self.model = torch.compile(self.model, backend="inductor")
        for p in self.model.parameters():
            p.requires_grad = trainable
    def forward(self, x):
        x = self.model(x)
        return x   
    
from safetensors.torch import load_file
import torch
import timm
import torch.nn as nn

class ImageEncoder(nn.Module):
    """
    Encode images to a fixed size vector
    """

    def __init__(
        self, model_name='resnet50', num_classes=0, pretrained=True, trainable=True, weights_path=None
    ):
        super().__init__()
        # Create the model using timm
        self.weights_path = "/cluster/datastore/aniketag/allData/pytrochWeights/model.safetensors"

        self.model = timm.create_model(
            model_name, pretrained=False, num_classes=num_classes, global_pool="max"
        )
        
        # Load weights from the safetensors file if provided
        if self.weights_path:
            state_dict = load_file(self.weights_path)
            self.model.load_state_dict(state_dict)
            print(f"Loaded weights from {self.weights_path}")

        # Set trainability of the model parameters
        for p in self.model.parameters():
            p.requires_grad = trainable

    def forward(self, x):
        x = self.model(x)
        return x

# Usage
#weights_path = "/cluster/datastore/aniketag/allData/pytrochWeights/model.safetensors"
#encoder = ImageEncoder1(model_name='mobilenetv2_100', num_classes=1000, weights_path=weights_path)

# self.fe= ImageEncoder(model_name='mobilenetv2_100', num_classes=0, pretrained=True, trainable=False)
