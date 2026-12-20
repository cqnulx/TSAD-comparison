import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tsad_benchmark.__main__ import main
from tsad_benchmark.official import command


class CommandTests(unittest.TestCase):
    def test_mixed_inputs_labels_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path / "train.npy", np.arange(64))
            (path / "test.csv").write_text("20\n22\n200\n", encoding="utf8")
            (path / "labels.csv").write_text("0\n0\n1\n", encoding="utf8")
            out = path / "scores.csv"
            args = [
                "tsad-compare",
                "--method",
                "PCA",
                "HBOS",
                "--train",
                str(path / "train.npy"),
                "--test",
                str(path / "test.csv"),
                "--labels",
                str(path / "labels.csv"),
                "--output",
                str(out),
            ]
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as log:
                main()
            self.assertIn("AUROC=1.0000", log.getvalue())
            result = np.genfromtxt(out, delimiter=",", names=True)
            self.assertEqual(result.dtype.names, ("PCA", "HBOS"))
            self.assertEqual(result["PCA"].argmax(), 2)
            self.assertEqual(len(result), 3)

    def test_official_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "scripts/multivariate_detection/detect_label/CICIDS_script"
            folder.mkdir(parents=True)
            (folder / "isolationforestski.sh").write_text(
                """python ./scripts/run_benchmark.py --model-name tods.isolationforestski --model-hyper-params '{"value": 3}' """,
                encoding="utf8",
            )
            argv = command(tmp, "IsolationForest", "CICIDS", "detect_label")
            self.assertEqual(argv[-1], '{"value": 3}')
            self.assertEqual(argv[0], sys.executable)
            (folder / "External.sh").write_text(
                "python ./scripts/run_benchmark.py --model-name local.External", encoding="utf8"
            )
            self.assertEqual(command(tmp, "External", "CICIDS", "detect_label")[-1], "local.External")
            with self.assertRaises(ValueError):
                command(tmp, "../External", "CICIDS", "detect_label")
            with self.assertRaises(ValueError):
                command(tmp, "TranAD", "MSL")
            with self.assertRaises(ValueError):
                command(tmp, "PCA", "../MSL")


if __name__ == "__main__":
    unittest.main()
