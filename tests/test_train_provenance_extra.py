#!/usr/bin/env python3
"""Proweniencja git, hparams z argumentów run_training, --deterministic, --no-decay-norm-bias (bez treningu, bez GPU)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

import train_cnn  # noqa: E402


class _Stop(Exception):
    pass


class TinyNet(nn.Module):
    def __init__(self, with_protos: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 2)
        if with_protos:
            self.smpc_prototypes = nn.Parameter(torch.randn(6, 4))


class TestGitProvenance(unittest.TestCase):
    def test_real_repo_returns_hash_and_flag(self):
        prov = train_cnn.get_git_provenance()
        if prov["git_commit"] is None:
            self.skipTest("git niedostępny")
        self.assertRegex(prov["git_commit"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(prov["git_dirty"], bool)

    def test_missing_git_binary_tolerated(self):
        with mock.patch.object(train_cnn.subprocess, "run", side_effect=FileNotFoundError("git")):
            self.assertEqual(train_cnn.get_git_provenance(), {"git_commit": None, "git_dirty": None})

    def test_not_a_repo_tolerated(self):
        err = subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])
        with mock.patch.object(train_cnn.subprocess, "run", side_effect=err):
            self.assertEqual(train_cnn.get_git_provenance(), {"git_commit": None, "git_dirty": None})

    def test_dirty_flag_from_porcelain(self):
        outs = [mock.Mock(stdout="abc123\n"), mock.Mock(stdout=" M ml/train_cnn.py\n")]
        with mock.patch.object(train_cnn.subprocess, "run", side_effect=outs):
            self.assertEqual(train_cnn.get_git_provenance(), {"git_commit": "abc123", "git_dirty": True})
        outs = [mock.Mock(stdout="abc123\n"), mock.Mock(stdout="")]
        with mock.patch.object(train_cnn.subprocess, "run", side_effect=outs):
            self.assertEqual(train_cnn.get_git_provenance(), {"git_commit": "abc123", "git_dirty": False})


class TestHparamsFromCode(unittest.TestCase):
    def _run_until_loaders(self, **kwargs):
        captured = {}
        real = train_cnn.hparams_from_call_args

        def spy(call_args):
            captured["hparams"] = real(call_args)
            return captured["hparams"]

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(train_cnn, "hparams_from_call_args", side_effect=spy) as m_spy, \
                mock.patch.object(train_cnn, "get_git_provenance",
                                  return_value={"git_commit": "f" * 40, "git_dirty": False}), \
                mock.patch.object(train_cnn, "create_pytorch_dataloaders", side_effect=_Stop):
            with self.assertRaises(_Stop):
                train_cnn.run_training(Path(tmp) / "ds", Path(tmp) / "out", device_name="cpu", **kwargs)
        return captured.get("hparams"), m_spy

    def test_empty_hparams_built_from_arguments(self):
        hp, _ = self._run_until_loaders(epochs=7, lr=5e-4, seed=42, use_smpc=True,
                                        normal_composition={"real": 0.8, "oe": 0.1, "synth": 0.1})
        self.assertIsNotNone(hp)
        self.assertEqual(hp["epochs"], 7)
        self.assertEqual(hp["lr"], 5e-4)
        self.assertEqual(hp["seed"], 42)
        self.assertTrue(hp["use_smpc"])
        self.assertEqual(hp["weight_decay"], 3e-4)  # wartość domyślna też zapisana
        self.assertFalse(hp["deterministic"])
        self.assertFalse(hp["no_decay_norm_bias"])
        self.assertEqual(hp["normal_composition"], {"real": 0.8, "oe": 0.1, "synth": 0.1})
        self.assertIsInstance(hp["dataset_dir"], str)
        self.assertNotIn("hparams", hp)
        import json
        json.dumps(hp)  # musi dać się zapisać do test_evaluation_summary.json

    def test_cli_hparams_kept(self):
        _, m_spy = self._run_until_loaders(hparams={"epochs": 3, "from_cli": True})
        m_spy.assert_not_called()


class TestDeterministicFlag(unittest.TestCase):
    def test_enable_deterministic_mode(self):
        prev = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            train_cnn.enable_deterministic_mode(123)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            a = torch.rand(3)
            train_cnn.enable_deterministic_mode(123)
            self.assertTrue(torch.equal(a, torch.rand(3)))
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=prev_warn)

    def test_default_run_does_not_enable(self):
        with mock.patch.object(train_cnn, "enable_deterministic_mode") as m_det, \
                mock.patch.object(train_cnn, "create_pytorch_dataloaders", side_effect=_Stop), \
                tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(_Stop):
                train_cnn.run_training(Path(tmp), Path(tmp) / "out", device_name="cpu")
            m_det.assert_not_called()
            with self.assertRaises(_Stop):
                train_cnn.run_training(Path(tmp), Path(tmp) / "out", device_name="cpu", deterministic=True, seed=5)
            m_det.assert_called_once_with(5)

    def test_cli_flags_default_off(self):
        src = (PROJECT_ROOT / "ml" / "train_cnn.py").read_text(encoding="utf-8")
        self.assertIn('"--deterministic", action="store_true", default=False', src)
        self.assertIn('"--no-decay-norm-bias", action="store_true", default=False', src)


class TestNoDecayNormBias(unittest.TestCase):
    def test_default_non_smpc_single_group(self):
        net = TinyNet()
        opt = train_cnn.build_optimizer(net, lr=1e-3, weight_decay=3e-4, use_smpc=False)
        self.assertEqual(len(opt.param_groups), 1)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 3e-4)
        self.assertEqual(len(opt.param_groups[0]["params"]), len(list(net.parameters())))

    def test_default_smpc_recipe_unchanged(self):
        net = TinyNet(with_protos=True)
        opt = train_cnn.build_optimizer(net, lr=1e-3, weight_decay=3e-4, use_smpc=True, smpc_proto_lr_mult=0.5)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 3e-4)
        self.assertEqual(opt.param_groups[0]["lr"], 1e-3)
        self.assertEqual(len(opt.param_groups[0]["params"]), len(list(net.parameters())) - 1)
        self.assertIs(opt.param_groups[1]["params"][0], net.smpc_prototypes)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertEqual(opt.param_groups[1]["lr"], 5e-4)

    def test_flag_excludes_1d_params(self):
        net = TinyNet()
        opt = train_cnn.build_optimizer(net, lr=1e-3, weight_decay=3e-4, use_smpc=False, no_decay_norm_bias=True)
        decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        self.assertEqual(opt.param_groups[0]["weight_decay"], 3e-4)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertEqual(decay_ids, {id(net.conv.weight), id(net.fc.weight)})
        self.assertEqual(no_decay_ids, {id(net.conv.bias), id(net.bn.weight), id(net.bn.bias), id(net.fc.bias)})
        self.assertTrue(all(g["lr"] == 1e-3 for g in opt.param_groups))

    def test_flag_with_smpc_keeps_proto_group(self):
        net = TinyNet(with_protos=True)
        opt = train_cnn.build_optimizer(net, lr=1e-3, weight_decay=3e-4, use_smpc=True,
                                        smpc_proto_lr_mult=0.5, no_decay_norm_bias=True)
        self.assertEqual(len(opt.param_groups), 3)
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [3e-4, 0.0, 0.0])
        self.assertIs(opt.param_groups[2]["params"][0], net.smpc_prototypes)
        self.assertEqual(opt.param_groups[2]["lr"], 5e-4)
        n_all = sum(len(g["params"]) for g in opt.param_groups)
        self.assertEqual(n_all, len(list(net.parameters())))

    def test_real_model_bias_and_bn_split(self):
        model = train_cnn.build_hdd_cnn_model(num_classes=4, use_smpc_head=True)
        decay, no_decay = train_cnn.split_decay_params(
            [(n, p) for n, p in model.named_parameters() if n != "smpc_prototypes"])
        self.assertTrue(decay and no_decay)
        self.assertTrue(all(p.ndim >= 2 for p in decay))
        self.assertTrue(all(p.ndim <= 1 for p in no_decay))


if __name__ == "__main__":
    unittest.main(verbosity=2)
