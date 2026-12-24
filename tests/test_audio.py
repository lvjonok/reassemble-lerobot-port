"""Run with python -m unittest discover -s tests from the repository root."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.port_reassemble import AUDIO_KEYS, write_sidecars


class AudioSidecars(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "audio/episode_000003"

    def write(self, data, enabled=True):
        write_sidecars(self.root, 3, data, raw_events=False, audio=enabled)

    def test_disabled_or_absent(self):
        self.write({"hand_audio": None}, enabled=False)
        self.write({})
        self.assertFalse(self.directory.exists())

    def test_invalid_arrays(self):
        for data in ([], [-1], [256], [[1, 2]], [0.5]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.write({"hand_audio": np.asarray(data)})
        self.assertFalse((self.directory / "hand.wav").exists())

    def test_exact_byte_input_and_atomic_failure(self):
        self.directory.mkdir(parents=True)
        dst = self.directory / "hand.wav"
        dst.write_bytes(b"existing")
        values = np.array([255, 251, 20, 196, 0], dtype=np.int64)
        with patch("scripts.port_reassemble.subprocess.run") as decoder:
            decoder.return_value.returncode = 1
            decoder.return_value.stderr = b"decode error"
            with self.assertRaisesRegex(ValueError, "decode error"):
                self.write({"hand_audio": values})
            self.assertEqual(decoder.call_args.kwargs["input"], bytes([255, 251, 20, 196, 0]))
        self.assertEqual(dst.read_bytes(), b"existing")
        self.assertEqual(list(self.directory.iterdir()), [dst])

    def test_reject_invalid_bitstream(self):
        with self.assertRaisesRegex(ValueError, "MP3 decode failed"):
            self.write({"hand_audio": np.zeros(4096, dtype=np.int64)})
        self.assertFalse((self.directory / "hand.wav").exists())

    @unittest.skipUnless(os.getenv("REASSEMBLE_AUDIO_H5"), "set REASSEMBLE_AUDIO_H5 to a source recording")
    def test_source_recording(self):
        import av
        import h5py

        with h5py.File(os.environ["REASSEMBLE_AUDIO_H5"], "r") as h5:
            self.write(h5)
            present = [cam for cam, key in AUDIO_KEYS.items() if key in h5]
            self.assertTrue(present)
            for cam in present:
                with self.subTest(camera=cam):
                    raw = h5[AUDIO_KEYS[cam]][:].astype(np.uint8).tobytes()
                    with av.open(io.BytesIO(raw), format="mp3") as stream:
                        track = stream.streams.audio[0]
                        rate = track.codec_context.sample_rate
                        channels = len(track.codec_context.layout.channels)
                        frames = sum(frame.samples for frame in stream.decode(audio=0))
                    info = sf.info(self.directory / f"{cam}.wav")
                    self.assertEqual(info.subtype, "PCM_32")
                    self.assertEqual(info.samplerate, 16000)
                    self.assertEqual(info.channels, channels)
                    self.assertAlmostEqual(info.frames, frames * 16000 / rate, delta=1)


if __name__ == "__main__":
    unittest.main()
