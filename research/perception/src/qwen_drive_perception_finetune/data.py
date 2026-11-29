"""Calibrated, undistorted Waymo Perception camera-only detection samples.

Wire fields follow the official dataset.proto and label.proto. No TensorFlow
runtime is needed. Missing cameras/calibration are errors, never black images.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from lidar_supervision.waymo_perception import _fields, iter_tfrecords

CAMERAS = ((1, 'FRONT', '<FRONT VIEW>'), (3, 'FRONT_RIGHT', '<FRONT RIGHT VIEW>'),
           (5, 'SIDE_RIGHT', '<RIGHT VIEW>'), (4, 'SIDE_LEFT', '<LEFT VIEW>'),
           (2, 'FRONT_LEFT', '<FRONT LEFT VIEW>'))
CLASS_MAP = {1: 0, 2: 4, 4: 2}  # vehicle, pedestrian, cyclist; signs are ignored
C = np.array([[0,-1,0],[0,0,-1],[1,0,0]], dtype=np.float64)


def doubles(value, wire):
    return np.frombuffer(value, dtype='<f8').tolist() if wire in (1,2) else [float(value)]


def box_from_fields(box):
    # QD/mmdet LiDAR boxes use dx along heading, dy laterally, despite w/l names.
    return [box[k] for k in (1,2,3,5,4,6,7)]


def parse(raw):
    fields = list(_fields(raw))
    context = next(v for n,w,v in fields if n == 1 and w == 2)
    name = next(v.decode() for n,w,v in _fields(context) if n == 1)
    timestamp = next(v for n,w,v in fields if n == 2)
    cameras, calibrations, labels = {}, {}, []
    for n,w,v in _fields(context):
        if n != 2 or w != 2:
            continue
        parts = list(_fields(v))
        cid = next(v for n,w,v in parts if n == 1)
        intrinsic = [a for n,w,v in parts if n == 2 for a in doubles(v,w)]
        transform = next(v for n,w,v in parts if n == 3)
        extrinsic = [a for n,w,v in _fields(transform) if n == 1 for a in doubles(v,w)]
        if len(intrinsic) != 9 or len(extrinsic) != 16:
            raise ValueError('Invalid calibration')
        calibrations[cid] = (np.array(intrinsic), np.array(extrinsic).reshape(4,4))
    for n,w,v in fields:
        if n == 4 and w == 2:
            parts = list(_fields(v))
            cameras[next(v for n,w,v in parts if n == 1)] = next(v for n,w,v in parts if n == 2)
        if n == 6 and w == 2:
            parts = {n:(w,v) for n,w,v in _fields(v)}
            box = {n:doubles(v,w)[0] for n,w,v in _fields(parts[1][1])}
            # Vehicle-frame gravity center. Do not use camera_synced_box here:
            # all predictions use one common LiDAR-frame timestamp.
            values = box_from_fields(box)
            kind = int(parts[3][1])
            visible_cam = parts.get(11,(2,b''))[1].decode()
            labels.append((values, CLASS_MAP.get(kind,-1), visible_cam,
                           int(parts.get(7,(0,0))[1]), parts[4][1].decode()))
    return name, int(timestamp), cameras, calibrations, labels


def visibility(points, projections, image_shapes, valid_pixels=None):
    """Frustum + rectification support; not a dense occlusion/free-space oracle.

    points are vehicle-frame XYZ; image shapes are (height,width).
    """
    points = np.asarray(points)
    out = np.zeros(len(points), dtype=bool)
    homogeneous = np.column_stack((points,np.ones(len(points))))
    for i,(projection,(h,w)) in enumerate(zip(projections,image_shapes)):
        q = homogeneous @ projection.T
        uv = q[:,:2] / np.maximum(q[:,2:3],1e-8)
        keep = (q[:,2] > .1) & np.isfinite(uv).all(1)
        keep &= (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        if valid_pixels is not None:
            ids = np.flatnonzero(keep)
            keep[ids] &= valid_pixels[i][uv[ids,1].astype(int), uv[ids,0].astype(int)]
        out |= keep
    return out


def pack(raw, output, split, source, width=896, height=512):
    name,timestamp,images,calibs,labels = parse(raw)
    output = Path(output)
    (output/'images').mkdir(parents=True,exist_ok=True)
    Ks,Rs,ts,Ps,masks,content = [],[],[],[],[],[]
    for cid,cam,tag in CAMERAS:
        if cid not in images or cid not in calibs:
            raise ValueError(f'{name}: missing {cam}')
        intrinsic,T = calibs[cid]
        image = cv2.imdecode(np.frombuffer(images[cid],np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Invalid JPEG')
        h,w = image.shape[:2]
        K = np.array([[intrinsic[0],0,intrinsic[2]],[0,intrinsic[1],intrinsic[3]],[0,0,1.]])
        scaled = K.copy(); scaled[0]*=width/w; scaled[1]*=height/h
        mx,my = cv2.initUndistortRectifyMap(K,intrinsic[4:9],None,scaled,(width,height),cv2.CV_32FC1)
        valid = (mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)
        rectified = cv2.remap(image,mx,my,cv2.INTER_LINEAR)
        if not cv2.imwrite(str(output/'images'/f'{cam}.jpg'),rectified):
            raise IOError('Failed to write image')
        R,t = T[:3,:3]@C.T,T[:3,3]
        projection = scaled @ np.column_stack((R.T,-R.T@t))
        Ks.append(scaled); Rs.append(R); ts.append(t); Ps.append(projection); masks.append(valid)
        content.extend([{'text':tag},{'image':cam}])
    boxes = np.array([l[0] for l in labels],dtype=np.float32).reshape(-1,7)
    classes = np.array([l[1] for l in labels],dtype=np.int64)
    # Native most-visible-camera metadata handles fully occluded labels, in
    # addition to geometric field of view. Blank visibility is NOT positive.
    camera_names = {c[1] for c in CAMERAS}
    known_visible = np.array([l[2] in camera_names and l[3]>0 for l in labels])
    geometric = visibility(boxes[:,:3],Ps,[(height,width)]*5,masks)
    positive = known_visible & geometric & (classes>=0)
    content.append({'text':'Analyze the current driving scene.'})
    (output/'frame.json').write_text(json.dumps(dict(dataset_type='nuplan',
        source_dataset='Waymo Perception v1.4.2',cam_order=[c[1] for c in CAMERAS],content=content)))
    np.savez_compressed(output/'calib.npz',cam_intrinsic=Ks,sensor2lidar_rotation=Rs,
        sensor2lidar_translation=ts,lidar2ego=np.eye(4,dtype=np.float32))
    np.savez_compressed(output/'gt.npz',boxes=boxes,labels=classes,positive=positive,
        projections=np.array(Ps),image_shapes=np.array([(height,width)]*5),valid_pixels=np.array(masks),
        most_visible_camera=np.array([l[2] for l in labels]),lidar_points=np.array([l[3] for l in labels]))
    return dict(token=output.name,scene=name,timestamp=timestamp,path=str(output),split=split,
                source=source,gt_boxes=len(boxes),visible_boxes=int(positive.sum()),cameras=5)


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.waymo_readonly/waymo_perception_v1_4_2'))
    p.add_argument('--output',type=Path,default=Path('outputs/perception_finetune'))
    p.add_argument('--train-scenes',type=int,default=16)
    p.add_argument('--dev-scenes',type=int,default=4)
    p.add_argument('--holdout-scenes',type=int,default=8)
    p.add_argument('--frames-per-scene',type=int,default=4)
    p.add_argument('--stride',type=int,default=20)
    p.add_argument('--reference-manifest',type=Path,
                   help='Keep existing development/holdout scenes fixed while expanding training')
    args=p.parse_args()
    entries=[]
    reference = json.loads(args.reference_manifest.read_text()) if args.reference_manifest else None
    if reference is not None:
        if reference.get('box_schema_version') != 2:
            raise ValueError('Reference must use verified QD box dimension schema v2')
        entries = list(reference['entries'])
        original_train = {e['scene'] for e in entries if e['split']=='train'}
        if len(original_train)>args.train_scenes:
            raise ValueError('Expansion cannot shrink the reference training split')
        excluded_sources = {Path(e['source']).name for e in entries}
    for official,count in [('training',args.train_scenes+args.dev_scenes),('validation',args.holdout_scenes)]:
        # Ignore incomplete downloader .gstmp files.
        paths=sorted({p.name:p for p in sorted((args.root/official).rglob('*.tfrecord'))}.values(), key=lambda p:p.name)
        if reference is not None:
            if official=='validation':
                continue
            count=args.train_scenes-len(original_train)
            paths=[p for p in paths if p.name not in excluded_sources]
        paths=paths[:count]
        if len(paths)!=count:
            raise ValueError(f'Insufficient complete {official} shards')
        for si,path in enumerate(paths):
            split='train' if reference is not None else ('holdout' if official=='validation' else ('train' if si<args.train_scenes else 'development'))
            for i,raw in enumerate(iter_tfrecords(path)):
                if i%args.stride==0:
                    token=path.name.split('_with_camera_labels')[0]+f'-{i:03d}'
                    row=pack(raw,args.output/'frames'/token,split,str(path))
                    entries.append(row)
                    print(split,token,row['visible_boxes'],flush=True)
                if i >= (args.frames_per_scene-1)*args.stride:
                    break
    scenes={s:{e['scene'] for e in entries if e['split']==s} for s in ('train','development','holdout')}
    assert not (scenes['train']&scenes['development'] or scenes['train']&scenes['holdout'] or scenes['development']&scenes['holdout'])
    manifest=dict(box_schema_version=2,entries=entries,supervision='Waymo laser_labels; visibility metadata + rectified camera frusta',
        box_timestamp='Frame LiDAR timestamp, NOT per-camera rolling-shutter synchronized boxes',
        coordinate='vehicle/ego, gravity center; dimensions dx=Waymo length,dy=Waymo width,dz=height',
        limitations='Static extrinsics; residual rolling shutter/time offsets are not corrected. No dense map/occupancy GT.',
        reference_manifest=str(args.reference_manifest) if reference is not None else None)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
