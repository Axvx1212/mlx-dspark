import json
import unittest

from fan_control import FanControl


class FanDaemon:
    def __init__(self):
        self.owner = "none"
        self.command = None
        self.temperature = 55
        self.calls = []
        self.fail_index = None
        self.fans = [
            dict(index=i, mode="auto", actual_rpm=1500, min_rpm=1200,
                 target_rpm=1500, max_rpm=limit)
            for i, limit in enumerate([5000, 6000])
        ]

    async def send(self, verb, **fields):
        self.calls.append(verb)
        if verb == "state":
            return {"state": {"owner": self.owner, "command": self.command}}
        if verb == "status":
            return {"statusJSON": json.dumps({"fans": self.fans,
                                              "temperatures": {"Tg05": self.temperature}})}
        if verb == "setfan":
            i, rpm = fields["fan"], fields["rpm"]
            if i == self.fail_index:
                raise ValueError("Fan write failed")
            self.fans[i].update(mode="manual", actual_rpm=rpm, target_rpm=rpm)
            self.owner, self.command = "app", f"setfan {i} {rpm}"
        if verb == "auto-if-app":
            self.owner, self.command = "none", None
            for fan in self.fans:
                fan.update(mode="auto", target_rpm=1500)


class FanPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.daemon = FanDaemon()
        self.policy = FanControl(self.daemon.send)

    async def test_two_ready_and_unload(self):
        await self.policy.update(1)
        self.assertEqual(self.daemon.calls, [])
        await self.policy.update(2)
        await self.policy.update(3)
        self.assertEqual(self.policy.status["label"], "60% active")
        self.assertEqual(self.policy.status["rpm"], [3000, 3600])
        self.assertEqual(self.daemon.calls.count("setfan"), 2)
        await self.policy.update(1)
        self.assertEqual(self.daemon.owner, "none")
        self.assertEqual(self.daemon.calls.count("auto-if-app"), 1)

    async def test_native_cooling_and_thermal_release(self):
        self.daemon.fans[1]["target_rpm"] = 4100
        await self.policy.update(2)
        self.assertNotIn("setfan", self.daemon.calls)
        self.daemon.fans[1]["target_rpm"] = 1500
        await self.policy.update(2)
        self.daemon.temperature = 88
        await self.policy.update(2)
        self.assertEqual(self.daemon.owner, "none")
        self.daemon.temperature = 81
        await self.policy.update(2)
        self.assertTrue(self.policy.status["thermal"])
        self.daemon.temperature = 74
        await self.policy.update(2)
        self.assertEqual(self.daemon.owner, "app")

    async def test_external_override_survives_unload(self):
        await self.policy.update(2)
        self.daemon.owner = "cli"
        await self.policy.update(1)
        self.assertNotIn("auto-if-app", self.daemon.calls)
        await self.policy.update(2)
        self.assertEqual(self.policy.status["label"], "Another fan control is active")

    async def test_partial_failure_releases_first_fan(self):
        self.daemon.fail_index = 1
        await self.policy.update(2)
        self.assertEqual(self.policy.status["label"], "Fan control unavailable")
        self.assertEqual(self.daemon.owner, "none")

    async def test_unresponsive_fan_releases(self):
        await self.policy.update(2)
        self.daemon.fans[0]["actual_rpm"] = 1000
        self.policy.set_at -= 30
        await self.policy.update(2)
        self.assertEqual(self.daemon.owner, "none")
        self.assertIn("did not reach", self.policy.status["detail"])


class RouterMaxTokensTests(unittest.TestCase):
    def test_effective_max_tokens_reserves_prompt_headroom(self):
        from mlx_router import effective_max_tokens

        self.assertEqual(effective_max_tokens(32768, 32768), 8192)
        self.assertEqual(effective_max_tokens(65536, 32768), 16384)
        self.assertEqual(effective_max_tokens(131072, 32768), 16384)
        self.assertEqual(effective_max_tokens(32768, 4096), 4096)
        self.assertEqual(effective_max_tokens(8192, 32768), 2048)
