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

"""Tests for the NumPy checkpoint restore path."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from jaxline import utils
from ml_collections import config_dict

from tapnet.utils import experiment_utils


class NumpyFileCheckpointerTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    checkpoint_dir = self.enterContext(tempfile.TemporaryDirectory())
    self.config = config_dict.ConfigDict({'checkpoint_dir': checkpoint_dir})
    self.checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint.npy')
    self.params = {'weight': np.array([1., 2.], dtype=np.float32)}
    self.model_state = {'count': np.array(3, dtype=np.int32)}
    self.broadcast = self.enterContext(
        mock.patch.object(utils, 'bcast_local_devices', side_effect=lambda x: x)
    )

  def restore(self, mode, checkpoint):
    np.save(self.checkpoint_path, checkpoint)
    checkpointer = experiment_utils.NumpyFileCheckpointer(self.config, mode)
    state = checkpointer.get_experiment_state('latest')
    state.experiment_module = SimpleNamespace(
        CHECKPOINT_ATTRS={
            '_params': 'params',
            '_state': 'state',
            '_opt_state': 'opt_state',
        },
        _opt_state=None,
    )
    checkpointer.restore('latest')
    return state

  def test_eval_restores_published_checkpoint(self):
    result = self.restore(
        'eval_davis_points', {'params': self.params, 'state': self.model_state}
    )
    exp = result.experiment_module
    self.assertEqual(result.global_step, 0)
    np.testing.assert_array_equal(exp._params['weight'], self.params['weight'])
    np.testing.assert_array_equal(exp._state['count'], self.model_state['count'])
    self.assertIsNone(exp._opt_state)
    self.assertEqual(self.broadcast.call_count, 2)

  def test_full_checkpoint_preserves_training_state(self):
    checkpoint = {
        'global_step': 42,
        'params': self.params,
        'state': self.model_state,
        'opt_state': {'count': np.array(42, dtype=np.int32)},
    }
    for mode in ('train', 'eval_davis_points'):
      with self.subTest(mode=mode):
        result = self.restore(mode, checkpoint)
        self.assertEqual(result.global_step, 42)
        self.assertEqual(result.experiment_module._opt_state['count'], 42)

  def test_train_requires_training_state(self):
    checkpoint = {'params': self.params, 'state': self.model_state}
    with self.assertRaisesRegex(KeyError, 'global_step'):
      self.restore('train', checkpoint)
    checkpoint['global_step'] = 42
    with self.assertRaisesRegex(KeyError, 'opt_state'):
      self.restore('train', checkpoint)

  def test_eval_requires_model_state(self):
    with self.assertRaisesRegex(KeyError, 'state'):
      self.restore('eval_davis_points', {'params': self.params})


if __name__ == '__main__':
  unittest.main()
