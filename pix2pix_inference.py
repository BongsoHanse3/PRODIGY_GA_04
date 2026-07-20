import torch
import torch.nn as nn
import argparse
import os
import urllib.request
from PIL import Image
import torchvision.transforms as transforms
import torchvision.utils as vutils
import functools

# Define the U-Net Skip Connection Block used in the original Pix2Pix
class UnetSkipConnectionBlock(nn.Module):
    # Initialize the block
    def __init__(self, outer_nc, inner_nc, input_nc=None,
                 submodule=None, outermost=False, innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        super(UnetSkipConnectionBlock, self).__init__()
        # Store whether this is the outermost block
        self.outermost = outermost
        # Determine if we should use bias (no bias if BatchNorm is used)
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
            
        # Set input channels if not provided
        if input_nc is None:
            input_nc = outer_nc
            
        # Define downsampling convolution
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4,
                             stride=2, padding=1, bias=use_bias)
        # Define LeakyReLU for downsampling
        downrelu = nn.LeakyReLU(0.2, True)
        # Define ReLU for upsampling
        uprelu = nn.ReLU(True)

        # Build the outermost block
        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        # Build the innermost block (bottleneck)
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, norm_layer(outer_nc)]
            model = down + up
        # Build intermediate blocks
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            down = [downrelu, downconv, norm_layer(inner_nc)]
            up = [uprelu, upconv, norm_layer(outer_nc)]

            # Add dropout if specified
            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        # Create sequential model from list of layers
        self.model = nn.Sequential(*model)

    # Forward pass with skip connections
    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            # Concatenate input with output of submodule (skip connection)
            return torch.cat([x, self.model(x)], 1)

# Define the complete U-Net Generator model for Pix2Pix
class UnetGenerator(nn.Module):
    # Initialize the Generator
    def __init__(self, input_nc=3, output_nc=3, num_downs=8, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=True):
        super(UnetGenerator, self).__init__()
        # Construct unet structure from the innermost block outwards
        unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=norm_layer, innermost=True)
        # Add intermediate layers with ngf * 8 filters
        for i in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer, use_dropout=use_dropout)
        # Gradually reduce the number of filters
        unet_block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        # Add the outermost layer
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer)

    # Define the forward pass
    def forward(self, input):
        # Pass input through the network
        return self.model(input)

# Function to download the pretrained weights if they do not exist
def download_weights(weights_path):
    # URL for the official facades_label2photo model
    url = "http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth"
    print(f"Downloading pretrained Pix2Pix weights from {url}...")
    # Download the file to the local path
    urllib.request.urlretrieve(url, weights_path)
    print(f"Successfully downloaded weights to {weights_path}")

# Function to generate a dummy image if none is provided
def create_dummy_image(path):
    print(f"Creating a dummy input image at {path} since none was provided.")
    # Create a new RGB image of size 256x256 (simulating a facades label)
    img = Image.new('RGB', (256, 256), color=(255, 0, 0)) # Red background
    # Save the dummy image
    img.save(path)

# Main execution function
def main():
    # Setup argument parser
    parser = argparse.ArgumentParser(description="Pix2Pix Inference Script")
    parser.add_argument("--input", type=str, default="input.png", help="Path to input image")
    args = parser.parse_args()
    
    # Create input image if missing
    if not os.path.exists(args.input):
        create_dummy_image(args.input)
        
    # Open the input image
    input_img = Image.open(args.input).convert("RGB")
    
    # Define transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Apply transformations and add batch dimension
    img_tensor = transform(input_img).unsqueeze(0)
    
    # Select device (GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Instantiate the official Generator model
    generator = UnetGenerator(input_nc=3, output_nc=3, num_downs=8, norm_layer=nn.BatchNorm2d, use_dropout=True)
    
    # Path for weights
    weights_path = "facades_label2photo.pth"
    
    # Download weights if not present locally
    if not os.path.exists(weights_path):
        download_weights(weights_path)
        
    print(f"Loading real pretrained Pix2Pix weights from {weights_path}")
    # Load state dict, mapping locations to the selected device
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    # Load weights into generator
    generator.load_state_dict(state_dict)
        
    # Move model to device
    generator.to(device)
    # Set model to evaluation mode
    generator.eval()
    # Move tensor to device
    img_tensor = img_tensor.to(device)
    
    print("Running inference through the Pix2Pix Generator...")
    # Inference without gradients
    with torch.no_grad():
        output_tensor = generator(img_tensor)
        
    # Save the output image
    output_path = "result.png"
    vutils.save_image(output_tensor.data, output_path, normalize=True, value_range=(-1, 1))
    
    print(f"Successfully generated output image and saved to {output_path}")

# Run script
if __name__ == "__main__":
    main()
