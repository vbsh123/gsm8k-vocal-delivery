import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v2 import utils


class GpuLockTests(unittest.TestCase):
    def test_poll_releases_for_idle_or_self_only(self):
        own = str(os.getpid())
        other = str(os.getpid() + 1)
        for replies, waits in [
            ([""], 0),
            ([own], 0),
            ([other, ""], 1),
            ([f"{own}\n{other}\n", own], 1),
        ]:
            with self.subTest(replies=replies), tempfile.TemporaryDirectory() as root:
                with (
                    patch.object(utils, "ROOT", Path(root)),
                    patch.object(utils.subprocess, "check_output", side_effect=replies),
                    patch.object(utils.time, "sleep") as sleep,
                    utils.gpu(),
                ):
                    self.assertEqual(sleep.call_count, waits)
