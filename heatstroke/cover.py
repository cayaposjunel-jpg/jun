"""python heatstroke/cover.py  ->  heatstroke/cover.png (1080x1920)"""
import os
import numpy as np
from PIL import Image, ImageDraw
import art

def cover():
    t = 3.0
    img = art.gradient([(0,(20,4,30)),(110,(110,14,30)),(215,(235,90,30)),(319,(60,14,24))])
    art.glow(img, 90, 175, 95, (150,80,10))
    d = ImageDraw.Draw(img)
    for i in range(16):                                   # sun rays
        a = i * np.pi / 8
        d.line([90+np.cos(a)*62, 175+np.sin(a)*62, 90+np.cos(a)*130, 175+np.sin(a)*130], fill=(255,150,50))
    # bust of the transparent body, enlarged in square pixels
    fig = Image.new('RGB', (art.W, art.H), (0,0,0))
    art.body(fig, t, {'brain':1,'heart':1}, edge=(255,230,120), fill=(34,14,44))
    crop = fig.crop((40,38,140,178)).resize((150,210), Image.NEAREST)
    mask = Image.fromarray((np.array(crop).sum(2) > 0).astype(np.uint8)*255)
    img.paste(crop, (15,92), mask)
    d = ImageDraw.Draw(img)
    art.text(d, "WHAT HAPPENS", 12, (255,240,220), 2)
    art.text(d, "IF YOUR BODY", 32, (255,240,220), 2)
    art.text(d, "REACHES", 54, (255,240,220), 4)
    art.text(d, "42°C?", 262, (255,225,60), 5)
    return img.resize((1080,1920), Image.NEAREST)

if __name__ == '__main__':
    cover().save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cover.png'))
