# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for TAPVid-3D metrics."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tapnet.tapvid3d.evaluation import metrics


def _perfect_prediction_inputs(order):
  """Returns inputs where the prediction equals the ground truth."""
  rng = np.random.default_rng(0)
  num_frames, num_points = 10, 4
  tracks = rng.uniform(1.0, 5.0, size=(num_points, num_frames, 3))
  occluded = np.zeros((num_points, num_frames), dtype=bool)
  if order == 't n':
    tracks = np.swapaxes(tracks, 0, 1)
    occluded = occluded.T
  query_points = np.zeros((num_points, 3))
  intrinsics = np.array([100.0, 100.0, 50.0, 50.0])
  return occluded, tracks, query_points, intrinsics


class ComputeTapvid3dMetricsTest(parameterized.TestCase):

  @parameterized.parameters(
      ('median', 't n'),
      ('per_trajectory', 't n'),
      ('per_trajectory', 'n t'),
      ('local_neighborhood', 't n'),
      ('local_neighborhood', 'n t'),
  )
  def test_unbatched_perfect_prediction_scores_one(self, scaling, order):
    occluded, tracks, query_points, intrinsics = _perfect_prediction_inputs(
        order
    )
    out = metrics.compute_tapvid3d_metrics(
        gt_occluded=occluded,
        gt_tracks=tracks,
        pred_occluded=occluded,
        pred_tracks=tracks,
        intrinsics_params=intrinsics,
        scaling=scaling,
        query_points=query_points,
        order=order,
    )
    # Per-video metrics carry a singleton video axis, matching the shape
    # evaluate_model.py uses for videos that fail to load.
    self.assertEqual(out['average_jaccard'].shape, (1,))
    np.testing.assert_allclose(out['average_jaccard'], [1.0])
    np.testing.assert_allclose(out['occlusion_accuracy'], [1.0])

  @parameterized.parameters('per_trajectory', 'local_neighborhood')
  def test_unbatched_trackwise_perfect_prediction(self, scaling):
    occluded, tracks, query_points, intrinsics = _perfect_prediction_inputs(
        't n'
    )
    out = metrics.compute_tapvid3d_metrics(
        gt_occluded=occluded,
        gt_tracks=tracks,
        pred_occluded=occluded,
        pred_tracks=tracks,
        intrinsics_params=intrinsics,
        scaling=scaling,
        query_points=query_points,
        order='t n',
        get_trackwise_metrics=True,
    )
    np.testing.assert_allclose(out['average_jaccard'], 1.0)

  def test_per_trajectory_recovers_constant_depth_scale(self):
    # Predictions at half the ground-truth scale should score perfectly
    # once per-trajectory scaling matches depth on the query frame, even
    # when the query frame is not frame 0.
    occluded, tracks, query_points, intrinsics = _perfect_prediction_inputs(
        't n'
    )
    query_points[:, 0] = 3
    out = metrics.compute_tapvid3d_metrics(
        gt_occluded=occluded,
        gt_tracks=tracks,
        pred_occluded=occluded,
        pred_tracks=tracks * 0.5,
        intrinsics_params=intrinsics,
        scaling='per_trajectory',
        query_points=query_points,
        order='t n',
    )
    np.testing.assert_allclose(out['average_jaccard'], [1.0])


if __name__ == '__main__':
  absltest.main()
