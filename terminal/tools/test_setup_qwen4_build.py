"""Qwen4 --build on Linux uses the local CUDA toolkit and never fetches an engine."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import qwen4_family as family  # noqa: E402


class Qwen4Build(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "engine"
        for src in (self.src, self.src / "src" / "q4lite"):
            src.mkdir(parents=True, exist_ok=True)
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")
        self.nvcc = self.root / "cuda-13" / "bin" / "nvcc"
        self.nvcc.parent.mkdir(parents=True)
        self.cuda_lib = self.nvcc.parent.parent / "lib64"
        self.cuda_lib.mkdir()
        self.gpu = {"index": 0, "arch": 90, "archs": [90], "name": "H200", "vram_gb": 141}
        self.commands = []
        for patch in (
            mock.patch.object(setup, "ROOT", self.root / "terminal"),
            mock.patch.object(setup, "home", return_value=self.root / "terminal"),
            mock.patch.object(setup, "engine_src", return_value=self.src),
            mock.patch.object(setup, "WIN", False),
            mock.patch.object(setup.sys, "platform", "linux"),
            mock.patch.object(setup, "CONTROL", False),
            mock.patch.object(setup, "SHAPE_ENGINE", {"shape": family.SHAPE, "program": family.STRATA_PROGRAM}),
            mock.patch.object(setup, "gpus", return_value=[self.gpu]),
            mock.patch.object(setup, "install_build_tools", return_value=(str(self.nvcc), None)),
            mock.patch.object(setup, "cmake_build", side_effect=self.compile),
            mock.patch.object(setup, "llama_cpp_if_here", return_value=None),
            mock.patch.object(setup, "cuda_lib_dirs", return_value=[]),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def compile(self, src, build, target, defs, vcvars, bat):
        self.commands.append((src, build, target, defs))
        build.mkdir(parents=True, exist_ok=True)
        (build / target).write_bytes(b"compiled test executable")
        if target == family.GGUF_PROGRAM:
            (build / setup.KQ_LIB).write_bytes(b"kernel library")

    def step(self, build=True):
        with mock.patch.object(setup, "shape_engine_fetch") as fetch, contextlib.redirect_stdout(io.StringIO()):
            result = setup.shape_engine_step(argparse.Namespace(build=build, yes=True), self.gpu, "none", cuda_tk=13)
        return result, fetch

    def test_strata_build_targets_h200_with_cuda13_and_records_local_executable(self):
        (_, eng, meta, libs, _, _), fetch = self.step()
        fetch.assert_not_called()
        src, _, target, defs = self.commands[0]
        self.assertEqual(src, self.src / "src" / "q4lite")
        self.assertEqual(target, family.STRATA_PROGRAM)
        self.assertIn("-DQ4LITE_CUDA_ARCH=90", defs)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={self.nvcc}", defs)
        self.assertEqual(meta["archs"], [90])
        self.assertEqual(meta["toolkit"], 13)
        self.assertIn(str(self.cuda_lib), libs)
        self.assertEqual(setup.engine_exe(eng), str(eng / family.STRATA_EXE))
        self.assertTrue((eng / family.STRATA_EXE).is_file())
        self.assertEqual(json.loads((eng / "BUILD.json").read_text())["source"], "local")

    def test_gguf_build_selects_q4_lite_geometry_and_copies_kernel_library(self):
        setup.SHAPE_ENGINE.pop("program")
        (_, eng, _, _, _, _), fetch = self.step()
        fetch.assert_not_called()
        src, _, target, defs = self.commands[0]
        self.assertEqual(src, self.src)
        self.assertEqual(target, family.GGUF_PROGRAM)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", defs)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=90", defs)
        self.assertEqual(setup.engine_exe(eng), str(eng / family.EXE))
        self.assertEqual((eng / setup.KQ_LIB).read_bytes(), b"kernel library")

    def test_main_install_builds_strata_for_the_selected_cuda_toolkit(self):
        # install_qwen4_main sets the shape without a program, including for .strata tiers.
        setup.SHAPE_ENGINE.pop("program")
        args = argparse.Namespace(build=True, yes=True, backend="cuda")
        with mock.patch.object(setup, "shape_engine_fetch") as fetch, contextlib.redirect_stdout(io.StringIO()):
            _, eng, meta, libs, _, _ = setup.qwen4_engine_result(args, self.gpu, False, [], 12)
        fetch.assert_not_called()
        (src, _, target, defs), = self.commands
        self.assertEqual((src, target), (self.src, "strata"))
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", defs)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=128", defs)
        self.assertIn("-DSTRATA_EXPERIMENTAL_SM60=ON", defs)
        self.assertEqual(meta["toolkit"], 12)
        self.assertIn(str(self.cuda_lib), libs)
        self.assertEqual(setup.engine_exe(eng), str(eng / family.EXE))

    def test_sycl_does_not_start_a_cuda_build(self):
        args = argparse.Namespace(build=True, backend="sycl")
        with mock.patch.object(setup, "shape_engine_fetch", return_value=None) as fetch:
            setup.shape_engine_step(args, {"index": 0}, "none")
        fetch.assert_called_once_with(args, backend="sycl")
        self.assertEqual(self.commands, [])

    def test_build_failure_stops_without_downloading_an_engine(self):
        with mock.patch.object(setup, "cmake_build", side_effect=SystemExit(1)), \
                mock.patch.object(setup, "shape_engine_fetch") as fetch, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                setup.shape_engine_step(argparse.Namespace(build=True, yes=True), self.gpu, "none", cuda_tk=13)
        fetch.assert_not_called()
        self.assertNotIn("local_exe", setup.SHAPE_ENGINE)

    def test_without_build_the_existing_download_path_is_used(self):
        from strata_control import shape_engine
        found = mock.Mock(root=self.root / "released", version="0.1.74", backend="cuda")
        with mock.patch.object(setup, "shape_engine_fetch", return_value=found) as fetch, \
                mock.patch.object(shape_engine, "ensure") as ensure:
            setup.shape_engine_step(argparse.Namespace(build=False), self.gpu, "none", cuda_tk=13)
        fetch.assert_called_once()
        self.assertEqual(self.commands, [])
        ensure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
