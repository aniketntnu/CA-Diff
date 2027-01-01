import torch
import torch.nn as nn

class StyleLoss(nn.Module):
    def __init__(self, feature_extractor):
        """
        Initialize the Style Loss module.
        :param feature_extractor: A pre-trained model (e.g., VGG) to extract features from images.
        """
        super(StyleLoss, self).__init__()
        self.feature_extractor = feature_extractor.eval()  # Ensure feature extractor is in eval mode
        for param in self.feature_extractor.parameters():
            param.requires_grad = False  # Freeze feature extractor

    def gram_matrix(self, features):
        """
        Calculate the Gram matrix from the features.
        :param features: Tensor of shape (batch_size, num_channels, height, width)
        :return: Gram matrix (batch_size, num_channels, num_channels)
        """
        (batch_size, num_channels, height, width) = features.size()
        features = features.view(batch_size, num_channels, height * width)
        G = torch.bmm(features, features.transpose(1, 2))  # Batch matrix-matrix multiplication
        return G / (num_channels * height * width)  # Normalize by the number of elements

    def forward(self, generated_image, target_image):
        """
        Compute the style loss between the generated and target images.
        :param generated_image: The generated image (e.g., from your model).
        :param target_image: The target/reference style image.
        :return: Style loss between the generated and target images.
        """
        # Extract features from both generated and target images
        gen_features = self.feature_extractor(generated_image)
        target_features = self.feature_extractor(target_image)

        style_loss = 0.0
        # Calculate the Gram matrix and style loss at each layer
        for gen_feat, target_feat in zip(gen_features, target_features):
            gen_gram = self.gram_matrix(gen_feat)
            target_gram = self.gram_matrix(target_feat)
            style_loss += nn.functional.mse_loss(gen_gram, target_gram)

        return style_loss
