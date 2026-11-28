"""Procedural flat-mounted sample tray and independent detector passes."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="trayscan-raster-p3-v1"
TRAINING_LABEL="P-3 · Synthetic sample tray"


def tray_image(index):
    y,x=np.indices((HEIGHT,WIDTH))
    slab=(x>=30)&(x<=434)&(y>=37)&(y<=253)
    image=np.zeros((HEIGHT,WIDTH,3))+[102,105,99]
    image[slab]=[202,191,172]
    fading=6.5*np.cos(x/85)+3.2*np.sin(y/39)
    image[slab]+=fading[slab,None]
    rails=slab&((x<=35)|(x>=429)|(y<=42)|(y>=248))
    image[rails]=[143,133,116]
    rng=np.random.default_rng(187)
    for cx,cy,radius,colour in [(105,98,27,[122,79,62]),(193,91,17,[81,108,115]),
                                (279,105,32,[145,127,95]),(366,104,22,[71,90,83]),
                                (103,181,22,[152,118,96]),(194,184,35,[95,121,109]),
                                (285,183,26,[161,133,117]),(365,188,31,[115,105,143])]:
        axis=(x-cx)*(1.1 if cx%2 else .9)
        r=np.hypot(axis,(y-cy)*.87)
        wobble=2.4*np.sin(x/6+y/8)+1.6*np.cos(y/5-x/4)
        pebble=r+wobble<=radius
        shade=(3*np.sin(x/3-y/5)+8*np.cos(y/6)+12*np.maximum(radius/2-r,0)/radius)
        image[pebble]=np.asarray(colour)+shade[pebble,None]
        grains=pebble&(rng.random((HEIGHT,WIDTH))>.95)
        image[grains]+=[20,18,12]
    for cx,colour in ((57,[49,95,149]),(410,[172,91,50]),(367,[111,154,128])):
        patch=(abs(x-cx)<10)&(y>=17)&(y<=32)
        image[patch]=colour
    ink=(x>=59)&(x<=404)&(y==230)
    image[ink]=[86,84,77]
    if index==2:
        image[99,153]=[225,224,218]
    raw=np.rint(np.clip(image,0,255)).astype(np.uint8)
    pict=Image.fromarray(raw)
    ImageDraw.Draw(pict).text((75,20),"P-3 SAMPLE TRAY", fill=(45,51,56))
    return np.asarray(pict)


def survey_frames():
    start=datetime(2026,11,28,8,48,tzinfo=timezone.utc)
    titles=("P-3 · Source pass","P-3 · Complementary pass","P-3 · Brighter repeat","P-3 · Reference surface")
    frames=[]
    for i,title in enumerate(titles):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (0,1):
            native[96:103,149+i*15:153+i*15]=False
        scene=Scene.read({"name":title,"captured_at":(start+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"Synthetic overhead tray scanner",
            "specimen_kind":"tray-source" if i==0 else "tray-repeat" if i<3 else "surface-reference",
            "specimen_part":"flat-tray" if i<3 else "surface-patch","mm_per_pixel":.025,
            "notes":"Procedural sample tray; passes already use the same raster."},synthetic=True)
        frames.append(Frame(tray_image(i),native,scene))
    return frames
