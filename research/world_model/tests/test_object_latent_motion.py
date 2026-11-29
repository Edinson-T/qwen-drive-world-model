import unittest

import torch

from qwen_drive_world_model.object_latent_motion import (
    ObjectBoxAutoencoder,
    box_state, decode_prediction, object_latent_loss,
)


class ObjectLatentMotionTest(unittest.TestCase):



    def test_box_state_round_trip_preserves_footprint(self):
        current = torch.tensor([[13., -5., 4., 2., .8], [1., 4., .6, .5, -1.1]])
        future = torch.tensor([[17., 2., 4.3, 2.1, -2.], [2., 3., .7, .6, 2.]])
        decoded = decode_prediction(box_state(future,current),current,torch.zeros(2))
        torch.testing.assert_close(decoded[:,:4], future[:,:4])
        torch.testing.assert_close((2*(decoded[:,4]-future[:,4])).cos(), torch.ones(2))



if __name__ == '__main__':
    unittest.main()
