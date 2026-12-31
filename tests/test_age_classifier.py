import io
import sys
import unittest
from pathlib import PurePosixPath, PureWindowsPath
from unittest.mock import patch

from src.age_classifier import _Unpickler, _prepare_fastai_import


class ClassifierPortabilityTests(unittest.TestCase):
    def test_unpickler_maps_concrete_paths_to_portable_path_types(self):
        unpickler = _Unpickler(io.BytesIO())

        self.assertIs(
            unpickler.find_class("pathlib._local", "PosixPath"), PurePosixPath
        )
        self.assertIs(
            unpickler.find_class("pathlib._local", "WindowsPath"), PureWindowsPath
        )

    def test_windows_disables_fastai_dataset_download_helpers_for_inference(self):
        with patch.dict(sys.modules):
            sys.modules.pop("fastdownload", None)
            with patch("src.age_classifier.sys.platform", "win32"):
                _prepare_fastai_import()
                fastdownload = sys.modules["fastdownload"]

                with self.assertRaisesRegex(RuntimeError, "during model inference"):
                    fastdownload.download_url("unused")

                with self.assertRaisesRegex(RuntimeError, "during model inference"):
                    fastdownload.FastDownload()


if __name__ == "__main__":
    unittest.main()
