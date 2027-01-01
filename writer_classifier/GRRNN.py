"""

    This code is for the following paper:
    
    Sheng He and Lambert Schomaker
    GR-RNN: Global-Context Residual Recurrent Neural Networks for Writer Identification
    Pattern Recognition
    
    @email: heshengxgd@gmail.com
    @author: Sheng He
    @Github: https://github.com/shengfly/writer-identification
    
"""
  
import torch
import torch.nn as nn
import math
import torchvision.models as models

class VGGnet(nn.Module):

    def __init__(self, input_channel):
        super().__init__()
        layers=[64,128,256,512]
        self.conv1 = self._conv(input_channel,layers[0])
        self.maxp1 = nn.MaxPool2d(2,stride=2)
        self.conv2 = self._conv(layers[0],layers[1])
        self.maxp2 = nn.MaxPool2d(2,stride=2)
        self.conv3 = self._conv(layers[1],layers[2])
        self.maxp3 = nn.MaxPool2d(2,stride=2)
        self.conv4 = self._conv(layers[2],layers[3])
        self.maxp4 = nn.MaxPool2d(2,stride=2)
        
        self.featv = nn.AdaptiveAvgPool2d((1,2))
        self.avg = nn.AdaptiveAvgPool2d(1)
        
    def _conv(self,inplance,outplance,nlayers=2):
        conv = []
        for n in range(nlayers):
            conv.append(nn.Conv2d(inplance,outplance,kernel_size=3,
                          stride=1,padding=1,bias=False))
            conv.append(nn.BatchNorm2d(outplance))
            conv.append(nn.ReLU(inplace=True))
            inplance = outplance
            
        conv = nn.Sequential(*conv)
               
        return conv
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.maxp1(x)
        x = self.conv2(x)
        x = self.maxp2(x)
        x = self.conv3(x)
        x = self.maxp3(x)
        xfeat = x
        x = self.conv4(x)
        x = self.maxp4(x)
        x = torch.flatten(self.avg(x),1)
        return x,xfeat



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
        if weights_path:
                
            state_dict = torch.load(weights_path, map_location='cuda:1' if torch.cuda.is_available() else 'cpu')
            #self.resnet50.load_state_dict(state_dict)
       
            self.model.load_state_dict(state_dict)
            print("\n\t pretrained weights loaded successfully!!!")        
    
        for p in self.model.parameters():
            p.requires_grad = trainable
            
        #self.final_layer = nn.Linear(1000, num_classes)
         
    def forward(self, x):
        
        #print("\n\t 1.x.shape:",x.shape)
        
        if 0:#x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)  # Repeat the 1 channel to create 3 channels
        
        #print("\n\t 2.x.shape:",x.shape)
        
        if 0:
            
            x = self.model(x)
            intermediate_output = x.clone()
            #x = self.final_layer(x)
            

        # Check if the input has 1 channel and repeat it to 3 channels
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)  # Repeat the single channel to 3 channels (batch, 3, height, width)


        intermediate_output = self.model.features[6](x)  # Extract output after a specific layer
        
        # Now pass through the rest of the network
        x = self.model.features[7:](intermediate_output)  # Remaining layers after the intermediate layer
        x = self.model.classifier(x.mean([2, 3]))  # Global average pooling and classification

            
        return x,intermediate_output  


class MobileNetV2WithHook(nn.Module):
    def __init__(self, model_name='mobilenet_v2', num_classes=0, pretrained=True, trainable=True):
        super(MobileNetV2WithHook, self).__init__()
        
        self.model = models.mobilenet_v2(pretrained=False)

        # Load pretrained weights if available
        weights_path = "/cluster/datastore/aniketag/writerClassification/writer-identification/model/mobilenet_v2-b0353104.pth"
        if weights_path:
            state_dict = torch.load(weights_path, map_location='cuda:1' if torch.cuda.is_available() else 'cpu')
            self.model.load_state_dict(state_dict)
            print("\n\t Pretrained weights loaded successfully!!!")        

        for p in self.model.parameters():
            p.requires_grad = trainable
        
        # Initialize hook
        self.intermediate_output = None
        
        # Register forward hook on the desired layer (e.g., layer 6)
        self.model.features[6].register_forward_hook(self.save_intermediate_output)

    def save_intermediate_output(self, module, input, output):
        """Hook function to save intermediate output"""
        self.intermediate_output = output

    def forward(self, x):
        # Repeat grayscale to RGB if necessary
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Forward pass through the model
        x = self.model(x)
        
        # Return final output and intermediate output from the hook
        return x, self.intermediate_output

# Example usage
#model = MobileNetV2WithHook(pretrained=False)
#input_tensor = torch.randn(1, 1, 224, 224)  # Grayscale input example
#output, intermediate_output = model(input_tensor)

#print("Final output shape:", output.shape)
#print("Intermediate feature map shape:", intermediate_output.shape)


        
class GRUcell(nn.Module):
    def __init__(self,inplance,hidden_size,bias=True):
        super().__init__()
        
        self.inplance = inplance
        self.hidden_size = hidden_size
        self.bias = bias
        
        #self.x2h = nn.Linear(512,3*hidden_size,bias=bias)
        #self.h2h = nn.Linear(1000,3*hidden_size,bias=bias)
        
        self.x2h = nn.Linear(inplance,3*hidden_size,bias=bias)
        self.h2h = nn.Linear(hidden_size,3*hidden_size,bias=bias)
        
        self.reset_parameters()
        
        
    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            w.data.uniform_(-std,std)
    
    def forward(self,x,hidden):
        
        #print("0.x.shape:",x.shape)
        x = x.view(-1,x.size(1))
        #print("1.x.shape:",x.shape)

        gate_x = self.x2h(x)
        #print("3.hidden.shape:",hidden.shape)

        gate_h = self.h2h(hidden)
        
        
        i_r,i_i,i_n = gate_x.chunk(3,1)
        h_r,h_i,h_n = gate_h.chunk(3,1)
        
        resetgate = torch.sigmoid(i_r+h_r)
        inputgate = torch.sigmoid(i_i+h_i)
        
        newgate = torch.tanh(i_n + (resetgate*h_n))
        hy = (1-inputgate) * newgate + inputgate * hidden
        
        return hy

        
class GrnnNet(nn.Module):
    def __init__(self,input_channel,num_classes,mode='vertical'):
        super().__init__()
        
        self.mode = mode
    
        #self.net = mobilenet_v2()  #VGGnet(input_channel)
        
        self.net = MobileNetV2WithHook()
        
        self.avg = nn.AdaptiveAvgPool2d(1)
        #self.ada = nn.Linear(32,512) # 256
        
        self.ada = nn.Linear(256,512) # 256

        self.linear = nn.Linear(1000,512)
        self.conv = nn.Conv2d(32,256,kernel_size=3)
        
        self.rnn = GRUcell(512,512)
        self.classifier = nn.Linear(512,num_classes)
       
    def forward(self,x):
        glf,feat = self.net(x)

        #print("\n\t 1.glf.shape:",glf.shape," feat.shape:",feat.shape)
        # mobilenet glf.shape: torch.Size([1, 1000])  feat.shape: torch.Size([1, 32, 8, 16])
        # glf.shape: torch.Size([1, 512])  feat.shape: torch.Size([1, 256, 8, 16]) no base change 
        #glf.shape: torch.Size([1, 512])  feat.shape: torch.Size([1, 256, 8, 16])
        
        glf = self.linear(glf)
        feat = self.conv(feat)
        
        if 'vertical' in self.mode:
            seq = feat.size()[-1]//2
            
            for n in range(seq):
                s=2*n
                patch = feat[:,:,:,s:s+2]
                lx = torch.flatten(self.avg(patch),1)
                lx = self.ada(lx)

                glf =  self.rnn(lx,glf) + lx

                if n == 0:
                    glfa = glf 
                else:
                    glfa = glfa + glf
            
            logits = self.classifier(glfa)

        if 'horzontal' in self.mode:
            seq = feat.size()[-2]
            
            for n in range(seq):
                patch = feat[:,:,n,:].unsqueeze(2)
                lx = torch.flatten(self.avg(patch),1)
                lx = self.ada(lx)
                glf =  self.rnn(lx,glf)+lx

                if n == 0:
                    glfa = glf 
                else:
                    glfa = glfa + glf
            
            logits = self.classifier(glfa)
        
        #print("\n\t glfa.shape:",glfa.shape)
        
        return logits,glfa

    

if __name__ == '__main__':
    
    x = torch.rand(1,1,64,128)
    
    mod = GrnnNet(1,672,mode='horzontal')
    
    logits,glfa = mod(x)
    
    print(logits.shape)
    
    
    