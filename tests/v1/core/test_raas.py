# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

import pytest

from vllm.v1.core.sched.raas import RaasConfig, ResourceAwareAdmission

pytestmark = pytest.mark.cpu_test


class TestResourceAwareAdmission(unittest.TestCase):
    def test_pressure_drains_without_repeated_decreases(self):
        controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
        self.assertEqual(controller.update(0, 0.96, 47, 17, 0), "high_kv_pressure")
        self.assertEqual(controller.limit, 48)
        self.assertIsNone(controller.update(1, 0.99, 47, 17, 0))
        controller.update(5, 0.99, 47, 17, 0)
        self.assertEqual(controller.limit, 36)
        for now in range(6, 20):
            self.assertIsNone(controller.update(now, 0.99, 47, 17, 0))
        self.assertEqual(controller.limit, 36)

    def test_new_preemptions_are_deduplicated_and_bursts_coalesced(self):
        controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
        self.assertEqual(controller.update(0, 0.5, 47, 17, 1), "new_preemption")
        self.assertIsNone(controller.update(0.01, 0.5, 46, 18, 2))
        self.assertEqual(controller.limit, 48)
        self.assertTrue(controller.should_check(1, 2))
        self.assertEqual(controller.update(1, 0.5, 46, 18, 2), "new_preemption")
        for now in range(2, 15):
            controller.update(now, 0.5, 35, 18, 2)
        self.assertEqual(controller.limit, 36)
        self.assertEqual(controller.shrinks, 2)

    def test_recovery_requires_waiting_saturation_and_cooldown(self):
        for running, waiting, expected in [(48, 0, 48), (40, 8, 48), (48, 8, 56)]:
            with self.subTest(running=running, waiting=waiting):
                controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
                controller.update(0, 0.96, 47, 17, 0)
                for now in range(1, 6):
                    controller.update(now, 0.5, running, waiting, 0)
                self.assertEqual(controller.limit, 48)
                controller.update(6, 0.5, running, waiting, 0)
                self.assertEqual(controller.limit, expected)

    def test_threshold_noise_does_not_accumulate_low_pressure_time(self):
        controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
        controller.update(0, 0.99, 47, 17, 0)
        for now in range(1, 20):
            controller.update(now, 0.84 if now % 2 else 0.86, 48, 16, 0)
        self.assertEqual(controller.limit, 48)

    def test_limits_respect_one_and_configured_maximum(self):
        controller = ResourceAwareAdmission(8, RaasConfig(enabled=True))
        for now in range(10):
            controller.update(now, 0.99, 8, 16, now + 1)
        self.assertEqual(controller.limit, 1)
        controller.update(11, 0.1, 1, 16, 10)
        controller.update(16, 0.1, 1, 16, 10)
        self.assertEqual(controller.limit, 8)

    def test_replay_measured_case_15_decisions(self):
        controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
        observations = [
            (0, 0.96334, 47, 17, 0),
            (7.2, 0.99653, 47, 17, 0),
            (15.8, 0.97811, 46, 18, 1),
            (37, 0.54569, 27, 37, 1),
            (42.3, 0.54569, 27, 37, 1),
            (117.8, 0.71111, 35, 29, 1),
        ]
        limits = []
        for observation in observations:
            if controller.update(*observation):
                limits.append(controller.limit)
        self.assertEqual(limits, [48, 36, 27, 35, 43])

    def test_reject_invalid_parameters_and_counter_resets(self):
        for options in [
            dict(enabled="true"),
            dict(increase=0),
            dict(decrease=1),
            dict(low=0.96),
            dict(check_seconds=0),
            dict(cooldown=float("inf")),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                RaasConfig(**options)
        controller = ResourceAwareAdmission(64, RaasConfig(enabled=True))
        controller.update(0, 0.5, 47, 17, 1)
        with self.assertRaises(ValueError):
            controller.update(1, 0.5, 47, 17, 0)


if __name__ == "__main__":
    unittest.main()
