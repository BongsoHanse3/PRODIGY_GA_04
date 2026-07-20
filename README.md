# Pix2Pix: AI Image Magic

Welcome to our Image-to-Image translation project! 

Ever wished you could take a simple, blocky layout of a building and have AI instantly turn it into a photorealistic photo? That's exactly what we are doing here using a fascinating piece of AI tech called **Pix2Pix**. 

With just one Python script, you can feed an input image to our AI, and it will draw you a brand-new translated output (saving it directly as `result.png` for you!).

---

##  So, how does the magic work?

### 1. What's a GAN?
Imagine two artists in a room. 
- One is the **Generator (the Forger)**: Their job is to paint fake images that look as real as possible.
- The other is the **Discriminator (the Detective)**: Their job is to look at images and guess if they are real photos or the Forger's fake paintings.

They constantly try to outsmart each other. As they practice, the Forger gets *so good* that the Detective can't tell the difference anymore! This duo is called a **Generative Adversarial Network (GAN)**.

### 2. What makes it "Conditional" (cGAN)?
Usually, a GAN draws stuff from total random noise. But what if we want to give the AI some instructions? 
A **cGAN** (Conditional GAN) gives the AI a "condition"—like a sketch, a label map, or a text prompt—and says, *"Hey, draw a real photo, but make sure it matches this exact layout!"*

### 3. What is Pix2Pix?
Pix2Pix is basically the rockstar of cGANs for images! It uses a few clever tricks:
- **U-Net Generator:** Think of this as the AI's brain holding onto the "big picture" and the "tiny details" at the same time using shortcuts called skip connections.
- **PatchGAN Discriminator:** Instead of looking at the whole image at once, the Detective looks at small square "patches" of the image to make sure the textures and tiny details look super crisp.
- **L1 Loss:** This is a fancy way of saying the AI is penalized if its painting doesn't physically align with your original sketch. 

---

## Getting Started

Ready to try it out? You'll need Python 3.7+ and PyTorch installed on your computer.

**1. Clone or download this folder to your computer.**

**2. Set up a virtual environment (optional, but a great habit!):**
```bash
python -m venv venv
# On Mac/Linux:
source venv/bin/activate  
# On Windows:
venv\Scripts\activate
```

**3. Install the magic ingredients:**
```bash
pip install torch torchvision pillow
```

---

##  How to Use It

Running the project is super easy. Just pop open your terminal in this folder and run:

```bash
python pix2pix_inference.py
```

**Want to use your own image?** 
No problem! Just tell the script where to find it:
```bash
python pix2pix_inference.py --input path_to_your_image.png
```
*(If you don't provide an image, don't worry! The script will automatically draw a dummy input for you so you can still see the magic happen).*

Check your folder afterward—you'll see a brand new `result.png` waiting for you! 🎉

---

## Model Weights

The pretrained Pix2Pix model (`facades_label2photo.pth`) is not included in this repository because it exceeds GitHub's file size limit (100MB+).

You can download it from the official source and place it in the project folder before running:
- [facades_label2photo.pth](http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth)

*(Note: The `pix2pix_inference.py` script is set up to automatically download this file for you on its first run if it doesn't find it locally!)*
