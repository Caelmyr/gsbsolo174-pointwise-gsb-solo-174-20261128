"""Preserve single-pass support and native paired measurements in a fixed tray window."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share, summaries
from .export import REPORT_ROWS_LIMIT
from .spatial import image_points, read_polygon, rectangle
from .values import InputError, integer, member, rounded, sequence, value_range


COVERAGE_PURPOSE = "coverage"
PAIRED_PURPOSE = "paired"
PURPOSES = (COVERAGE_PURPOSE, PAIRED_PURPOSE)
PURPOSE_TITLES = {COVERAGE_PURPOSE: "Coverage only", PAIRED_PURPOSE: "Point-by-point comparison"}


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


def recorded_purpose(params):
    return member(params.get("purpose",COVERAGE_PURPOSE),PURPOSES,"Tray window purpose")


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
    purpose=recorded_purpose(params)
    return {
        "title":"Tray window ledger","annotation":outline,
        "statistics":{
            "expected_window_pixels":int(inside.sum()),"observed_window_pixels":int(seen.sum()),
            "original_coverage":share(seen.sum(),inside.sum()),
            "mean_original_light":rounded(actual.mean(),6) if len(actual) else None,
        },
        "guidance":{"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"bounds_xyxy":bounds,"agreement_limit":agreement_limit(params),
                    "purpose":purpose,"purpose_label":PURPOSE_TITLES[purpose]},
        "legend":"Save the selected tray window with its purpose and report the measured native support.",
    },{"main":np.where(seen,light,np.nan),"support":seen,"selection":seen,"uncertain":inside&~native}


def positions(rows,maximum=8):
    listed=", ".join(f"({row['original_x']}, {row['original_y']})" for row in rows[:maximum])
    return listed+(" and %d more"%(len(rows)-maximum) if len(rows)>maximum else "")


def paired_evidence(a,a_valid,b,b_valid,inside,limit,purpose):
    """Reopen a fixed window on two real captures and apply the recorded purpose's rule."""
    first=inside&a_valid
    second=inside&b_valid
    union=first|second
    paired=first&second
    expected=int(inside.sum())
    uncovered=int((inside&~union).sum())
    conflict=paired&(np.abs(b-a)>limit)
    gaps=inside&~union if purpose==COVERAGE_PURPOSE else inside&~paired
    missing=[]
    rows,columns=np.nonzero(gaps)
    for y,x in zip(rows,columns,strict=True):
        missing.append({"original_x":int(x),"original_y":int(y),
                        "source_measured":bool(first[y,x]),"repeat_measured":bool(second[y,x])})
    conflicts=[]
    rows,columns=np.nonzero(conflict)
    for y,x in zip(rows,columns,strict=True):
        conflicts.append({"original_x":int(x),"original_y":int(y),
                          "source_light":rounded(a[y,x],8),"repeat_light":rounded(b[y,x],8),
                          "difference":rounded(b[y,x]-a[y,x],8),"outside_agreement":True})
    source_share=share(first.sum(),expected)
    repeat_share=share(second.sum(),expected)
    first_missing=int((inside&~first).sum())
    second_missing=int((inside&~second).sum())
    problems=[]
    if purpose==COVERAGE_PURPOSE:
        if uncovered:
            problems.append(f"{uncovered} original pixel(s) in the fixed box have no measured photograph at original {positions(missing)}")
        if conflicts:
            problems.append(f"{len(conflicts)} measured pair(s) differ beyond the saved tolerance at original {positions(conflicts)}; a coverage map cannot hide that evidence")
        usable=not uncovered and not conflicts
        reason=(
            "Every original pixel in the fixed box was measured at least once and no measured pair conflicts with the saved tolerance."
            if usable else "; ".join(problems)
        )
    else:
        if first_missing or second_missing:
            problems.append(
                f"{first_missing} pixel(s) are unmeasured in the first photograph and {second_missing} in the second "
                f"at original {positions(missing)}"
            )
        usable=first_missing==0 and second_missing==0
        reason=(
            "Both photographs measured every original pixel of the fixed box; the signed differences are kept as recorded."
            if usable else "; ".join(problems)+"; the full point-by-point table cannot be completed."
        )
    statistics={
        "expected_window_pixels":expected,"source_window_pixels":int(first.sum()),
        "repeat_window_pixels":int(second.sum()),"covered_at_least_once":int(union.sum()),
        "measured_in_both":int(paired.sum()),"native_conflicts":int(conflict.sum()),
        "source_only":int((first&~second).sum()),"repeat_only":int((second&~first).sum()),
        "not_measured":uncovered,
        "source_coverage":source_share,"repeat_coverage":repeat_share,
        "coverage_share":share(union.sum(),expected),
        "largest_absolute_difference":rounded(np.abs(b[paired]-a[paired]).max(),8) if paired.any() else None,
    }
    return observations(statistics,missing,conflicts,usable,reason,purpose,gaps)


def observations(statistics,missing,conflicts,usable,reason,purpose,gaps=None):
    return {
        "statistics":statistics,
        "decision":{"usable":bool(usable),"reason":reason},
        "missing":missing,"conflicts":conflicts,"gaps":gaps,
        "tray_window":{"purpose":purpose,"purpose_label":PURPOSE_TITLES[purpose]},
    }


def measurements(current,source,params):
    same_raster(current,source)
    if np.array_equal(current.rgb,source.rgb) and np.array_equal(current.valid,source.valid):
        raise InputError("Use two separate real photographs; one picture cannot stand in for both passes.")
    selected=params.get("window_finding")
    bounds=reopen_box(current,selected) if selected is not None else footprint(current,params)
    limit=agreement_limit(selected if selected is not None else params)
    purpose=recorded_purpose(selected if selected is not None else params)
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
    conflict=paired&(np.abs(change)>limit)
    counts=first.astype(np.uint8)+second.astype(np.uint8)
    table=[]
    rows,columns=np.nonzero(paired)
    for y,x in zip(rows,columns,strict=True):
        table.append({
            "original_x":int(x),"original_y":int(y),"source_light":rounded(a[y,x],8),
            "repeat_light":rounded(b[y,x],8),"difference":rounded(change[y,x],8),
            "outside_agreement":bool(conflict[y,x]),
        })
    evidence=paired_evidence(a,a_valid,b,b_valid,inside,limit,purpose)
    report={
        "title":"Tray pair review","annotation":outline,
        "statistics":evidence["statistics"],
        "pairs":table,
        "missing":evidence["missing"],
        "conflicts":evidence["conflicts"],
        "decision":evidence["decision"],
        "tray_window":{"bounds_xyxy":bounds,"agreement_limit":limit,
                       "purpose":purpose,"purpose_label":PURPOSE_TITLES[purpose]},
        "legend":"Coverage uses measured presence. The paired table keeps signed original differences, including disagreements.",
    }
    return report,{"main":np.where(union,counts,np.nan),"support":union,"paired":paired,
        "source_measured":first,"repeat_measured":second,
        "conflict":conflict,"missing":evidence["gaps"],
        "selection":paired,"uncertain":inside&~union}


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
