"""Build 120×60 m object histories with causal 16-frame association."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .waymo.build_instance_motion import HISTORY, detections, track_dense_boxes
from .waymo.motion_gt import ego_pose_from_state
from .protos import womd_pb2


def render(record, anchors):
    with Path(record['path']).open('rb') as source:
        source.seek(record['offset'])
        size, = struct.unpack('<Q', source.read(8))
        source.read(4)
        payload = source.read(size)
    scenario = womd_pb2.Scenario.FromString(payload)
    if scenario.scenario_id != record['scene']:
        raise ValueError('raw record identity mismatch')
    sdc = scenario.tracks[scenario.sdc_track_index]
    rows = []
    for anchor in anchors:
        pose = ego_pose_from_state(sdc.states[anchor])
        truth, _, truth_ids, _ = detections(scenario, anchor+10, pose)
        lookup = dict(zip(truth_ids.tolist(), truth))
        history_frames = [detections(scenario, anchor+offset, pose) for offset in range(-15, 1)]
        frames = []
        for boxes, classes, ids, velocity in history_frames:
            inside = (np.abs(boxes[:, :2]) <= (60, 30)).all(-1)
            frames.append((boxes[inside], classes[inside], ids[inside], velocity[inside]))
        boxes, classes, ids, _ = frames[-1]
        history, mask = track_dense_boxes(boxes, classes, [frame[:2] for frame in frames])
        target = np.zeros_like(boxes)
        valid = np.zeros(len(boxes), bool)
        for i, actor in enumerate(ids):
            if actor in lookup:
                target[i] = lookup[actor]
                valid[i] = True
        current, categories, ids, _ = history_frames[-1]
        cross = (np.abs(current[:, :2]) > (30, 15)).any(-1)
        crossing = [(lookup[i], c) for i, c, outside in zip(ids, categories, cross)
                    if outside and i in lookup]
        rows.append(((history, mask, classes, target, valid), crossing))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    parent = args.parent/'windows.npz'
    with np.load(parent) as data:
        fields = {key: data[key] for key in ('scene', 'anchor', 'split', 'actions', 'target_occ', 'cv_occ')}
        if 'validation_rows' in data:
            fields['validation_rows'] = data['validation_rows']
    scene, anchor = fields['scene'], fields['anchor']
    np.savez_compressed(args.output/'windows.npz', **fields)
    records = {row['scene']: row for row in json.loads(args.records.read_text())['records']}
    groups = {}
    for row, sid in enumerate(scene.tolist()):
        groups.setdefault(sid, []).append(row)
    ordered = list(groups.values())
    rows = [None] * len(scene)
    crossing = [None] * len(scene)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rendered = pool.map(render, [records[sid] for sid in groups],
                            [anchor[group].tolist() for group in ordered], chunksize=4)
        for batch, (group, result) in enumerate(zip(ordered, rendered, strict=True), 1):
            for row, (actors, entered) in zip(group, result, strict=True):
                rows[row], crossing[row] = actors, entered
            if batch % 128 == 0:
                print(f'{batch}/{len(ordered)} scenes', flush=True)
    keys = ('history', 'mask', 'category', 'target', 'valid')
    fields = list(zip(*rows, strict=True))
    offsets = np.r_[0, np.cumsum([len(row[0]) for row in rows])]
    np.savez_compressed(args.output/'wide_objects.npz', offsets=offsets,
                        **{key: np.concatenate(values) for key, values in zip(keys, fields, strict=True)})
    counts = [len(x) for x in crossing]
    pairs = [entry for group in crossing for entry in group]
    np.savez_compressed(args.output/'entering.npz', offsets=np.r_[0, np.cumsum(counts)],
                        boxes=np.array([x[0] for x in pairs], np.float32).reshape(-1, 5),
                        classes=np.array([x[1] for x in pairs], np.int64))
    (args.output/'protocol.json').write_text(json.dumps(dict(
        parent=str(args.parent), parent_sha256=hashlib.file_digest((args.parent/'windows.npz').open('rb'),'sha256').hexdigest(),
        windows=len(scene), history_offsets=HISTORY, association_frames=16,
        wide_bounds=[-60,60,-30,30], resolution=.6,
        object_range='filter each frame before geometric association; GT IDs only for supervision'), indent=2)+'\n')


if __name__ == '__main__':
    main()
