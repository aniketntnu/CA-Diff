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

class VGGnet(nn.Module):

    def __init__(self, input_channel=1):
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
        self.classifier = nn.Linear(512,105)
  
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
        
        x = self.classifier(x)
        return x,xfeat



import torch.nn as nn

import torchvision.models as models

# 1,num_classes=num_class,mode=self.mode
class VGGnet1(nn.Module):
    def __init__(self, input_channel,num_classes):
        super().__init__()
        layers = [64, 128, 256, 512]
        #self.resnet = models.resnet18(pretrained=True)
        self.resnet = models.resnet18(pretrained = False)#models.resnet18(pretrained=True)
        #self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])
        pretrained="/cluster/datastore/aniketag/writerClassification/writer-identification/resnet18-5c106cde.pth"
        self.resnet.load_state_dict(torch.load(pretrained))
        
        self.resnet.conv1 = self._conv(input_channel, layers[0])
        self.resnet.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.featv = nn.AdaptiveAvgPool2d((1, 2))
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(1000, num_classes)

    def _conv(self, inplanes, outplanes, nlayers=2):
        conv = []
        for n in range(nlayers):
            conv.append(nn.Conv2d(inplanes, outplanes, kernel_size=3,
                                  stride=1, padding=1, bias=False))
            conv.append(nn.BatchNorm2d(outplanes))
            conv.append(nn.ReLU(inplace=True))
            inplanes = outplanes

        conv = nn.Sequential(*conv)

        return conv

    def forward(self, x):
        #print("\n\t 1.x.shape:",x.shape)
        x = self.resnet(x)
        #print("\n\t 2.x.shape:",x.shape)

        #xfeat = x
        #x = self.featv(x)
        #x = torch.flatten(x, 1)
        x = self.linear(x)
        return x

class VGGNet2(nn.Module):

  def __init__(self):
    super().__init__()

    # Use pretrained ResNet-18, exclude final FC
    self.backbone = models.resnet18(pretrained=True)
    self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
    
    # Modify output channels of last conv block to 256
    self.backbone[-1] = nn.Conv2d(512, 256, kernel_size=3, padding=1)

  def forward(self, x):

    x = self.backbone(x)

    # Add a convolution to change spatial dimensions
    x = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)(x) 

    # Upsample to get 8x16 shape
    x = nn.PixelShuffle(2)(x)
    print(x.shape)
    
    return x
        
class GRUcell(nn.Module):
    def __init__(self,inplance,hidden_size,bias=True):
        super().__init__()
        
        self.inplance = inplance
        self.hidden_size = hidden_size
        self.bias = bias
        
        self.x2h = nn.Linear(inplance,3*hidden_size,bias=bias)
        self.h2h = nn.Linear(hidden_size,3*hidden_size,bias=bias)
        
        self.reset_parameters()
        
        
    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            w.data.uniform_(-std,std)
    
    def forward(self,x,hidden):
        x = x.view(-1,x.size(1))
        
        gate_x = self.x2h(x)
        gate_h = self.h2h(hidden)
        
        
        i_r,i_i,i_n = gate_x.chunk(3,1)
        h_r,h_i,h_n = gate_h.chunk(3,1)
        
        resetgate = torch.sigmoid(i_r+h_r)
        inputgate = torch.sigmoid(i_i+h_i)
        
        newgate = torch.tanh(i_n + (resetgate*h_n))
        hy = (1-inputgate) * newgate + inputgate * hidden
        
        return hy

        
class GrnnNet(nn.Module):
    def __init__(self,input_channel,num_classes=105,mode='vertical'):
        super().__init__()
        
        self.mode = mode
    
        self.net = VGGnet(input_channel)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.ada = nn.Linear(256,512)
        
        self.rnn = GRUcell(512,512)
        self.classifier = nn.Linear(512,num_classes)
       
    def forward(self,x):
        
        print("\n\t x.shape:",x.shape) # x.shape: torch.Size([512, 1, 64, 256])

        glf,feat = self.net(x)

        print("\n\t glf.shape:",glf.shape,"\t feat.shape:",feat.shape)
        
        # 	 glf.shape: torch.Size([512, 105]) 	 feat.shape: torch.Size([512, 256, 8, 32])

        #         glf.shape: torch.Size([1, 1])   feat.shape: torch.Size([1024, 1000])
        #         glf.shape: torch.Size([1024, 512])      feat.shape: torch.Size([1024, 256, 8, 16])


        if 'vertical' in self.mode:
            seq = feat.size()[-1]//2
            
            for n in range(seq):
                s=2*n
                # s= 0    feat.shape: torch.Size([1024, 1000])
                print("\n\t s=",s,"\t feat.shape:",feat.shape)
                # s= 0 	 feat.shape: torch.Size([512, 256, 8, 32])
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
        
        return logits

    

if __name__ == '__main__':
    
    x = torch.rand(256,1,64,256)
    
    model = GrnnNet(1,105,mode='vertical')
    
    #logits = mod(x)
    
    #print(logits.shape)
    
    
    #model = VGGnet1(1,672)
    dummy_input = torch.randn(512, 1, 64, 256)

    # Forward pass
    feat = model(dummy_input)

    # Print the output shapes
    #print("glf shape:", glf.shape)
    print("feat shape:", feat.shape)
    
