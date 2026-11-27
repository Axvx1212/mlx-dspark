"""Supervised fan requests through the local MacFanPro v1 daemon socket."""
import asyncio
import json
import time


async def request(verb, **fields):
    timeout = 30 if verb in {"setfan", "auto-if-app"} else 2
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_unix_connection("/var/run/macfanpro.sock")
        try:
            body = json.dumps(dict(v=1, verb=verb, oneshot=False, **fields)).encode()
            writer.write(len(body).to_bytes(4, "big") + body)
            await writer.drain()
            length = int.from_bytes(await reader.readexactly(4), "big")
            if not 0 < length <= 65536:
                raise ValueError("Invalid fan service response")
            result = json.loads(await reader.readexactly(length))
            if result.get("v") != 1 or result.get("ok") is not True:
                raise ValueError(result.get("message") or "Fan service rejected the request")
            return result
        finally:
            writer.close()
            await writer.wait_closed()


class FanControl:
    def __init__(self, send=request):
        self.send = send
        self.owned_commands = set()
        self.set_at = 0.0
        self.retry_at = 0.0
        self.status = {"label": "Waiting for model count"}

    async def release(self):
        if self.owned_commands:
            state = (await self.send("state"))["state"]
            if state["owner"] != "cli" and (
                state["owner"] == "none" or state.get("command") in self.owned_commands
            ):
                await self.send("auto-if-app")
            self.owned_commands.clear()

    async def update(self, loaded):
        try:
            if loaded < 2:
                await self.release()
                self.retry_at = 0.0
                self.status = {"label": "Standby · fewer than two models"}
                return
            if time.monotonic() < self.retry_at:
                return
            await self.apply()
        except Exception as error:
            self.status = {"label": "Fan control unavailable", "detail": str(error) or type(error).__name__}
            self.retry_at = time.monotonic() + 10
            # An interrupted write can change the mode before it reports failure.
            # If release fails, stop heartbeats and let the daemon watchdog expire.
            try:
                await self.release()
            except Exception:
                pass

    async def apply(self):
        state = (await self.send("state"))["state"]
        if state["owner"] != "none" and (
            state["owner"] != "app" or state.get("command") not in self.owned_commands
        ):
            self.owned_commands.clear()
            self.status = {"label": "Another fan control is active"}
            return

        sample = json.loads((await self.send("status"))["statusJSON"])
        fans = sample["fans"]
        if not fans or any(not 0 < f["min_rpm"] <= f["max_rpm"] for f in fans):
            raise ValueError("Fan speed limits unavailable")
        temps = [t for k, t in sample["temperatures"].items()
                 if k.startswith(("TC", "Tp", "Te", "TG", "Tg")) and 0 < t < 150]
        if not temps:
            raise ValueError("Temperature sensors unavailable")
        peak = max(temps)
        targets = [max(f["min_rpm"], round(f["max_rpm"] * 0.60)) for f in fans]
        actual = [f["actual_rpm"] for f in fans]

        # Keep hotter operation under firmware control. Use a lower temperature
        # for re-entry to avoid switching modes on each temperature sample.
        if peak >= 85 or (self.status.get("thermal") and peak >= 78):
            await self.release()
            self.status = {"label": "macOS thermal control", "thermal": True, "rpm": actual}
            return
        if state["owner"] == "none":
            self.owned_commands.clear()
            if any(f["mode"] not in ("auto", "system") for f in fans):
                self.status = {"label": "Another fan control is active", "rpm": actual}
                return
            if any(f["target_rpm"] > target + 30 for f, target in zip(fans, targets)):
                self.status = {"label": "macOS requests higher speed", "rpm": actual}
                return
            for f, target in zip(fans, targets):
                command = f"setfan {f['index']} {target}"
                self.owned_commands.add(command)
                await self.send("setfan", fan=f["index"], rpm=target)
            self.set_at = time.monotonic()
            label = "60% requested"
        else:
            reached = all(
                f["mode"] == "manual" and abs(f["actual_rpm"] - target) <= target * 0.05
                for f, target in zip(fans, targets)
            )
            if not reached and time.monotonic() - self.set_at > 20:
                raise ValueError("Fan speed did not reach the requested target")
            await self.send("heartbeat")
            label = "60% active" if reached else "60% requested"
        self.status = {"label": label, "rpm": actual, "target_rpm": targets}
