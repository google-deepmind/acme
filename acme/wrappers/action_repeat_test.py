# Copyright 2018 DeepMind Technologies Limited. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the action repeat wrapper."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from acme import wrappers
import dm_env


class ActionRepeatWrapperTest(parameterized.TestCase):

  @parameterized.parameters(1, 3)
  def test_step_on_new_environment(self, num_repeats):
    base_env = mock.Mock(spec=dm_env.Environment)
    first = dm_env.restart(observation=0)
    base_env.step.return_value = first
    env = wrappers.ActionRepeatWrapper(base_env, num_repeats=num_repeats)

    self.assertEqual(env.step(1), first)
    base_env.step.assert_called_once_with(1)

  def test_automatic_reset_after_last_timestep(self):
    base_env = mock.Mock(spec=dm_env.Environment)
    first = dm_env.restart(observation=0)
    base_env.step.side_effect = [
        dm_env.transition(reward=2., observation=1, discount=.5),
        dm_env.termination(reward=4., observation=2),
        first,
        dm_env.transition(reward=3., observation=1, discount=.5),
    ]
    env = wrappers.ActionRepeatWrapper(base_env, num_repeats=3)

    last = env.step(1)
    self.assertTrue(last.last())
    self.assertEqual(last.reward, 4.)
    self.assertEqual(last.discount, 0.)
    self.assertEqual(base_env.step.call_count, 2)

    self.assertEqual(env.step(1), first)
    self.assertEqual(base_env.step.call_count, 3)

  def test_accumulates_discounted_rewards(self):
    base_env = mock.Mock(spec=dm_env.Environment)
    base_env.step.side_effect = [
        dm_env.transition(reward=2., observation=1, discount=.5),
        dm_env.transition(reward=4., observation=2, discount=.5),
        dm_env.transition(reward=8., observation=3, discount=.5),
    ]
    env = wrappers.ActionRepeatWrapper(base_env, num_repeats=3)

    timestep = env.step(1)
    self.assertTrue(timestep.mid())
    self.assertEqual(timestep.reward, 6.)
    self.assertEqual(timestep.discount, .125)
    self.assertEqual(timestep.observation, 3)
    self.assertEqual(base_env.step.call_count, 3)


if __name__ == '__main__':
  absltest.main()
