"""Tests for the handshape detector's network (src/model.py) that need no download."""

import os
import sys
import unittest
from unittest import mock

from torchvision.models import ResNet50_Weights, resnet50

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import DETR  # noqa: E402


def fake_download(*args, **kwargs):
    return resnet50(weights=None).state_dict()


class Backbone(unittest.TestCase):
    def imagenet_requests(self, **options):
        """How many times building the network asks for the 98 MB ImageNet weights."""
        with (mock.patch.object(ResNet50_Weights, "get_state_dict", side_effect=fake_download) as get,
              mock.patch("model.get_logger"), mock.patch("model.ModelHandler")):   # no log files or tables
            DETR(num_classes=5, **options)
        return get.call_count

    def test_the_app_never_downloads_imagenet_weights(self):
        self.assertEqual(self.imagenet_requests(), 0)

    def test_training_without_a_checkpoint_still_can(self):
        self.assertEqual(self.imagenet_requests(imagenet_backbone=True), 1)


if __name__ == "__main__":
    unittest.main()
