from __future__ import annotations

import unittest

import numpy as np

from qwen_drive_world_model.waymo.perception_gt import (
    MapFeatureData,
    downsample_gt_bev,
    rasterize_boxes,
    rasterize_map_features,
)


class PerceptionGtRasterTests(unittest.TestCase):
    def test_map_box_raster_and_compression(self):
        feature = MapFeatureData(
            kind=5,
            subtype=1,
            points=np.asarray(
                [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                dtype=np.float64,
            ),
        )
        semantic = rasterize_map_features([feature], np.eye(4))
        boxes = np.asarray(
            [[10.0, 0.0, 1.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        occupancy = rasterize_boxes(boxes)
        compact = downsample_gt_bev(semantic, occupancy, (50, 100))
        self.assertEqual(semantic.shape, (200, 400))
        self.assertEqual(int((semantic == 3).sum()) > 0, True)
        self.assertEqual(int(occupancy.sum()) > 0, True)
        self.assertEqual(compact.shape, (9, 50, 100))
        self.assertEqual(compact.dtype, np.float16)
