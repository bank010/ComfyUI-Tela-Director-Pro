"""File references use presentation time at the Director's output frame rate."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

pkg = types.ModuleType("tela_resample_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

try:
    import av
    import torch
except ModuleNotFoundError:
    av = None
else:
    from tela_resample_test.io_lib import media_io


@unittest.skipUnless(av and shutil.which("ffmpeg"), "requires ComfyUI PyAV, torch and FFmpeg")
class TestFileVideoResampling(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.clip = Path(directory.name) / "video.mkv"

    def encode(self, fps, count, vfr=False):
        pixels = np.zeros((count, 16, 16, 3), dtype=np.uint8)
        pixels[:] = np.arange(count)[:, None, None, None] * 10
        cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16",
               "-r", str(fps), "-i", "pipe:0", "-f", "lavfi", "-i", "sine=frequency=410:sample_rate=32000:duration=0.5"]
        if vfr:
            # Four source pictures at 0, 1, 4 and 7 target ticks, ending at tick 8.
            cmd.extend(["-vf", "setpts='if(lt(N,2),N,N*3-2)'", "-fps_mode", "vfr"])
        cmd.extend(["-c:v", "ffv1", "-pix_fmt", "bgr0", "-c:a", "pcm_s16le", str(self.clip)])
        proc = subprocess.run(cmd, input=pixels.tobytes(), stderr=subprocess.PIPE)
        if vfr and proc.returncode and b"fps_mode" in proc.stderr:
            cmd[cmd.index("-fps_mode")] = "-vsync"  # FFmpeg < 5.1
            subprocess.run(cmd, input=pixels.tobytes(), check=True)
        else:
            self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))

    def read(self, start=0, count=None):
        frames, audio = media_io.load_video_file_resampled(self.clip, 24, count, start)
        return (frames[:, 0, 0, 0] * 255).round().tolist(), audio

    def test_vfr_uses_pts_and_slices_audio_on_output_clock(self):
        self.encode(24, 4, vfr=True)
        sequence, audio = self.read()
        self.assertEqual(sequence, [0, 10, 10, 10, 20, 20, 20, 30])
        part, part_audio = self.read(2, 3)
        self.assertEqual(part, sequence[2:5])
        self.assertTrue(torch.equal(part_audio["waveform"], audio["waveform"][..., 2667:6667]))
        self.assertEqual(self.read(8, 4), ([], None))
        self.assertEqual(self.read(0, 0), ([], None))

    def test_cfr_retains_endpoint_sampling_and_frame_limits(self):
        self.encode(30, 10)
        expected = (np.linspace(0, 9, 8).round() * 10).tolist()
        self.assertEqual(self.read()[0], expected)
        self.assertEqual(self.read(3, 4)[0], expected[3:7])
        self.assertEqual(self.read(7, 10)[0], expected[7:])

    def test_reader_decodes_only_the_requested_range_to_rgb(self):
        self.encode(24, 10)
        original = media_io._selected_rgb
        converted = []

        def count_rgb(frames, indices, rgb, width, height):
            def record(frame):
                converted.append(frame.pts)
                return rgb(frame)
            return original(frames, indices, record, width, height)

        with patch.object(media_io, "_selected_rgb", count_rgb):
            self.assertEqual(self.read(3, 2)[0], [30, 40])
        self.assertEqual(len(converted), 2)

    def test_opencv_fallback_when_pyav_is_missing(self):
        class Capture:
            index = -1

            def grab(self):
                self.index += 1
                return self.index < 10

            def retrieve(self):
                return True, np.full((2, 2, 3), self.index * 10, np.uint8)

            def get(self, attr):
                return 30 if attr == "fps" else 2

            def isOpened(self):
                return True

            def release(self):
                pass

        cv = types.SimpleNamespace(VideoCapture=lambda path: Capture(), CAP_PROP_FPS="fps",
                                   CAP_PROP_FRAME_WIDTH="w", CAP_PROP_FRAME_HEIGHT="h",
                                   COLOR_BGR2RGB=1, cvtColor=lambda x, _: x)
        with patch.dict(sys.modules, av=None, cv2=cv), patch.object(media_io, "load_audio_file", return_value=None):
            self.assertEqual(self.read(3, 2), ([40, 50], None))
