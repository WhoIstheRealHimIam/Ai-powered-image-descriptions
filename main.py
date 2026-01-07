from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from PIL import Image

def generateimagecaption():
    image_path="test.jpg"


    image = Image.open(image_path).convert("RGB")

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    inputs = processor(image , return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    print("Image: ", image_path)
    print("Caption: ", caption)


if __name__ == "__main__":
    generateimagecaption()