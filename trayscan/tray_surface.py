"""Native tray reference patches and original surface readings."""
import numpy as np

from .colour import luminance_from_frame,rgb_lab
from .cover import share
from .spatial import read_polygon
from .tray_capture import box_support,footprint,reopen_box,same_raster
from .values import integer, rounded, value_range


def floor_light(params):
    return value_range(params.get("surface_minimum",.23),"Recorded tray sample brightness minimum",0.,.99)


def patch_labels(frame,scope,minimum):
    plane,native=luminance_from_frame(frame)
    present=scope&native
    values=plane[present]
    bright=present&(plane>=minimum)
    result={
        "requested_pixels":int(scope.sum()),"native_pixels":int(present.sum()),
        "above_sample_light":int(bright.sum()),"coverage":share(present.sum(),scope.sum()),
        "median_light":rounded(np.median(values),6) if len(values) else None,
        "light_span":rounded(np.ptp(values),6) if len(values) else None,
    }
    return plane,native,present,bright,result


def inspect_surface(frame,params,bounds,title,save=False):
    scope,outline=box_support(frame.shape,bounds)
    threshold=floor_light(params)
    light,native,present,bright,statistics=patch_labels(frame,scope,threshold)
    report={"title":title,"annotation":outline,"statistics":statistics,
            "legend":"Measures actually observed apparent tray colour in the fixed patch."}
    if save:
        report["guidance"]={"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"bounds_xyxy":bounds,"surface_minimum":threshold}
    return report,{"main":np.where(present,light,np.nan),"support":present,"selection":bright,"uncertain":scope&~native}


def surface_ledger(frame,params):
    return inspect_surface(frame,params,footprint(frame,params),"Tray reference patch ledger",True)


def surface_repeat(frame,params):
    saved=params.get("surface_finding")
    bounds=reopen_box(frame,saved) if saved is not None else footprint(frame,params)
    return inspect_surface(frame,saved if saved is not None else params,bounds,"Tray reference patch repeat")


def sample_bands(frame,params):
    bounds=footprint(frame,params)
    native_region,outline=box_support(frame.shape,bounds)
    threshold=floor_light(params)
    light,valid,present,bright,_=patch_labels(frame,native_region,threshold)
    left,top,right,bottom=bounds
    stride=integer(params.get("band_height_px",10),"Native tray band depth",1,100)
    data=[]
    for y in range(top,bottom+1,stride):
        stop=min(y+stride,bottom+1)
        zone=np.s_[y:stop,left:right+1]
        all_pixels=native_region[zone]
        usable=present[zone]
        values=light[zone][usable]
        data.append({"original_y":y,"last_row":stop-1,
                     "observed_pixels":len(values),"expected_pixels":int(all_pixels.sum()),
                     "sample_light_pixels":int(bright[zone].sum()),
                     "native_coverage":share(len(values),all_pixels.sum()),
                     "mean_light":rounded(values.mean(),6) if len(values) else None})
    return {
        "title":"Native tray surface bands","annotation":outline,
        "statistics":{"original_bands":len(data),"native_tray_pixels":int(present.sum())},
        "bands":data,"legend":"Reports visibly measured details across horizontal original tray bands.",
    },{"main":np.where(present,light,np.nan),"support":present,"selection":bright,"uncertain":native_region&~valid}


def sample_cells(frame,params):
    outline,scope=read_polygon(params.get("points"),frame.shape)
    available=scope&frame.valid
    colour=rgb_lab(frame.rgb)
    size=integer(params.get("cell_px",14),"Native tray colour cell size",3,120)
    cells=[]
    layer=np.full(frame.shape,np.nan)
    for y in range(0,frame.shape[0],size):
        for x in range(0,frame.shape[1],size):
            patch=np.s_[y:y+size,x:x+size]
            mask=available[patch]
            if not np.any(mask):
                continue
            median=np.median(colour[patch][mask],axis=0)
            layer[patch][mask]=median[0]
            cells.append({"original_x":x,"original_y":y,"native_samples":int(mask.sum()),
                          "L":rounded(median[0],6),"a":rounded(median[1],6),"b":rounded(median[2],6)})
    return {
        "title":"Original tray colour samples","annotation":outline.tolist(),
        "statistics":{"colour_cell_count":len(cells),"measured_samples":int(available.sum())},
        "cells":cells,"legend":"Measures original photograph colours on the fixed detector grid.",
    },{"main":layer,"support":available,"selection":available}


def pair_surface(first,second,params):
    same_raster(first,second)
    outline,scope=read_polygon(params.get("points"),first.shape)
    a,valid_a=luminance_from_frame(first)
    b,valid_b=luminance_from_frame(second)
    paired=scope&valid_a&valid_b
    delta=np.where(paired,b-a,np.nan)
    limit=value_range(params.get("surface_change",.10),"Tray appearance light change threshold",.001,1)
    changed=paired&(np.abs(delta)>=limit)
    values=delta[paired]
    return {
        "title":"Paired native tray appearance","annotation":outline.tolist(),
        "statistics":{"paired_samples":int(paired.sum()),"paired_coverage":share(paired.sum(),scope.sum()),
                      "mean_signed_change":rounded(values.mean(),6) if len(values) else None,
                      "changed_native_samples":int(changed.sum())},
        "legend":"Compares two true native illumination readings on the same tray grid.",
    },{"main":delta,"support":paired,"selection":changed,"uncertain":scope&~paired}
