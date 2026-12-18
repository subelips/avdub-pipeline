"""Regression tests for Qwen2 causal-LM loading on hybrid transformers trees.

On Kaggle, a stale transformers tree builds an incomplete lazy class mapping:
``AutoModelForCausalLM.from_pretrained`` raises ``Could not find
Qwen2ForCausalLM`` and the top-level / package-level lazy re-exports are also
missing. The concrete ``transformers.models.qwen2.modeling_qwen2`` module is a
real .py file that still imports. The loader must fall back to it.
"""
from __future__ import annotations

import importlib
import sys
import types
import unittest
from unittest import mock

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
import sys as _sys
_sys.path.insert(0, str(ROOT))

import translation.run_translation as rt


class _FakeModel:
    loaded_with = None

    @classmethod
    def from_pretrained(cls, model_id, **kw):
        cls.loaded_with = (model_id, kw)
        return ("MODEL", model_id)


def _transformers_stub(auto_raises=True, top_level_has_qwen=False,
                       package_has_qwen=False, concrete_ok=True):
    """Build a minimal fake `transformers` package tree in sys.modules."""
    tf = types.ModuleType("transformers")

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kw):
            if auto_raises:
                raise ValueError("Could not find Qwen2ForCausalLM in <module 'transformers'>")
            return ("AUTO", model_id)

    tf.AutoModelForCausalLM = FakeAutoModel
    tf.AutoTokenizer = object
    if top_level_has_qwen:
        tf.Qwen2ForCausalLM = _FakeModel

    models = types.ModuleType("transformers.models")
    qwen2 = types.ModuleType("transformers.models.qwen2")
    if package_has_qwen:
        qwen2.Qwen2ForCausalLM = _FakeModel

    modeling = types.ModuleType("transformers.models.qwen2.modeling_qwen2")
    if concrete_ok:
        modeling.Qwen2ForCausalLM = _FakeModel
    else:
        # A module that exists but has no class -> getattr raises AttributeError.
        pass
    return tf, models, qwen2, modeling


class QwenLoaderTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: sys.modules.get(k) for k in [
            "transformers", "transformers.models", "transformers.models.qwen2",
            "transformers.models.qwen2.modeling_qwen2"]}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def _install(self, tf, models, qwen2, modeling):
        sys.modules["transformers"] = tf
        sys.modules["transformers.models"] = models
        sys.modules["transformers.models.qwen2"] = qwen2
        sys.modules["transformers.models.qwen2.modeling_qwen2"] = modeling

    def test_auto_class_success_short_circuits(self):
        tf, models, qwen2, modeling = _transformers_stub(auto_raises=False)
        self._install(tf, models, qwen2, modeling)
        out = rt._load_qwen_causal_lm("some/model", quantization_config=None)
        self.assertEqual(out, ("AUTO", "some/model"))

    def test_hybrid_tree_falls_back_to_concrete_module(self):
        # auto missing, no top-level, no package-level lazy export, concrete present
        tf, models, qwen2, modeling = _transformers_stub()
        self._install(tf, models, qwen2, modeling)
        out = rt._load_qwen_causal_lm("some/model", quantization_config=None)
        self.assertEqual(out, ("MODEL", "some/model"))
        self.assertEqual(_FakeModel.loaded_with[0], "some/model")

    def test_top_level_export_used_when_concrete_missing(self):
        # auto missing, concrete module has no class, but package-level export exists
        tf, models, qwen2, modeling = _transformers_stub(
            concrete_ok=False, package_has_qwen=True)
        self._install(tf, models, qwen2, modeling)
        out = rt._load_qwen_causal_lm("some/model", quantization_config=None)
        self.assertEqual(out, ("MODEL", "some/model"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
