"""Preserve single-pass support and native paired measurements in a fixed tray window."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share, summaries
from .export import REPORT_ROWS_LIMIT
from .spatial import image_points, read_polygon, rectangle
from .values import InputError, integer, rounded, sequence, value_range


def same_raster(current, source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Use two photographs on the same original tray raster and in the same orientation.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Both tray photographs must have the same recorded original pixel spacing.")


def footprint(frame,params):
    h,w=frame.shape
    inputs=params.get("points") or [[w*.22,h*.28],[w*.73,h*.69]]
    rows,cols=rectangle(inputs,frame.shape)
    return [int(cols.start),int(rows.start),int(cols.stop)-1,int(rows.stop)-1]


def box_support(shape,bounds):
    left,top,right,bottom=bounds
    inside=np.zeros(shape,dtype=bool)
    inside[top:bottom+1,left:right+1]=True
    return inside,[[left,top],[right,top],[right,bottom],[left,bottom]]


def agreement_limit(params):
    return value_range(params.get("agreement_limit",.08),"Allowed same-site original light difference",0.,1.)


def reopen_box(frame,saved):
    if saved.get("grid")!=list(frame.shape) or saved.get("orientation")!=frame.metadata.orientation:
        raise InputError("Choose a repeat with the same raster as the saved tray.")
    h,w=frame.shape
    x0,y0,x1,y1=sequence(saved.get("bounds_xyxy"),"Saved tray window",4,4)
    left=integer(x0,"Original left",0,w-1)
    top=integer(y0,"Original top",0,h-1)
    return [left,top,integer(x1,"Original right",left,w-1),integer(y1,"Original bottom",top,h-1)]


def pass_ledger(frame,params):
    bounds=footprint(frame,params)
    inside,outline=box_support(frame.shape,bounds)
    light,native=luminance_from_frame(frame)
    seen=inside&native
    actual=light[seen]
    return {
        "title":"Tray window ledger","annotation":outline,
        "statistics":{
            "expected_window_pixels":int(inside.sum()),"observed_window_pixels":int(seen.sum()),
            "original_coverage":share(seen.sum(),inside.sum()),
            "mean_original_light":rounded(actual.mean(),6) if len(actual) else None,
        },
        "guidance":{"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"bounds_xyxy":bounds,"agreement_limit":agreement_limit(params)},
        "legend":"Save the selected tray window and report the measured native support.",
    },{"main":np.where(seen,light,np.nan),"support":seen,"selection":seen,"uncertain":inside&~native}


def measurements(current,source,params):
    same_raster(current,source)
    selected=params.get("window_finding")
    bounds=reopen_box(current,selected) if selected is not None else footprint(current,params)
    limit=agreement_limit(selected if selected is not None else params)
    inside,outline=box_support(current.shape,bounds)
    if int(inside.sum())>REPORT_ROWS_LIMIT:
        raise InputError("Use a tray window no larger than the native paired-table export limit.")
    a, a_valid=luminance_from_frame(source)
    b, b_valid=luminance_from_frame(current)
    first=inside&a_valid
    second=inside&b_valid
    union=first|second
    paired=first&second
    change=np.where(paired,b-a,np.nan)
    absolute=np.abs(change)
    conflict=paired&(absolute>limit)
    counts=first.astype(np.uint8)+second.astype(np.uint8)
    table=[]
    rows,columns=np.nonzero(paired)
    for y,x in zip(rows,columns,strict=True):
        table.append({
            "original_x":int(x),"original_y":int(y),"source_light":rounded(a[y,x],8),
            "repeat_light":rounded(b[y,x],8),"difference":rounded(change[y,x],8),
            "outside_agreement":bool(conflict[y,x]),
        })
    return {
        "title":"Tray pair review","annotation":outline,
        "statistics":{
            "expected_window_pixels":int(inside.sum()),"source_window_pixels":int(first.sum()),
            "repeat_window_pixels":int(second.sum()),"covered_at_least_once":int(union.sum()),
            "measured_in_both":int(paired.sum()),"native_conflicts":int(conflict.sum()),
            "source_only":int((first&~second).sum()),
            "repeat_only":int((second&~first).sum()),
            "not_measured":int((inside&~union).sum()),
            "largest_absolute_difference":rounded(absolute[paired].max(),8) if paired.any() else None,
            "coverage_share":share(union.sum(),inside.sum()),
        },
        "pairs":table,"tray_window":{"bounds_xyxy":bounds,"agreement_limit":limit},
        "legend":"Coverage uses measured presence. The paired table keeps signed original differences, including disagreements.",
    },{"main":np.where(union,counts,np.nan),"support":union,
        "selection":paired,"uncertain":inside&~union,"edge":conflict}


def material_islands(frame,params):
    outline,scope=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    usable=scope&native
    floor=value_range(params.get("sample_light_limit",.45),"Original light threshold for tray material",.005,.95)
    selected=usable&(light>=floor)
    groups,count=label(selected)
    size=integer(params.get("minimum_pixels",5),"Minimum listed tray region",1,15000)
    records=summaries(groups,light,frame.metadata.mm_per_pixel,size,100)
    chosen=np.isin(groups,[row["patch"] for row in records])
    return {
        "title":"Original tray material islands","annotation":outline.tolist(),
        "statistics":{"original_sample_pixels":int(selected.sum()),"measured_tray_pixels":int(usable.sum()),
                      "detected_tray_regions":count,"listed_regions":len(records)},
        "components":records,"legend":"Uses native sampled pixels to describe light islands on the tray.",
    },{"main":np.where(usable,light,np.nan),"support":usable,"selection":chosen,"uncertain":scope&~native}


def tray_row(frame,params):
    h,w=frame.shape
    locations=params.get("points") or [[w*.15,h*.46],[w*.82,h*.46]]
    a,b=np.rint(image_points(locations,frame.shape,"Original tray row ends",2,2)).astype(int).tolist()
    if a[1]!=b[1] or a[0]==b[0]:
        raise InputError("Mark two different positions in a single detector row.")
    left,right=sorted((a[0],b[0]))
    y=a[1]
    light,native=luminance_from_frame(frame)
    region=np.zeros(frame.shape,dtype=bool)
    region[y,left:right+1]=True
    keep=region&native
    return {
        "title":"Original tray row","annotation":[[left,y],[right,y]],
        "statistics":{"selected_pixels":right-left+1,"native_pixels":int(keep.sum()),
                      "native_coverage":share(keep.sum(),region.sum())},
        "profile":{"original_column":list(range(left,right+1)),
                   "luminance":[rounded(light[y,x],6) if native[y,x] else None for x in range(left,right+1)]},
        "legend":"Shows observed native tray light by column.",
    },{"main":np.where(keep,light,np.nan),"support":keep,"path":keep}
