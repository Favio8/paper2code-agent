"""End-to-end smoke test: generate a project, then import & run it.

This test exercises the *generated* project, not just the generator.
It does not require torch to be installed for the simple import paths,
but it does try to import the generated model / dataset modules.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from app.code_generator import generate_pytorch_project
from app.schemas import PaperInfo


def _make_paper() -> PaperInfo:
    return PaperInfo(
        title="Sentence-level Text Classification with CNNs",
        abstract=(
            "We train a TextCNN on small text classification benchmarks and "
            "report accuracy."
        ),
        task_type="text classification",
        domain="nlp",
        model_name="TextCNN",
        model_architecture="Embedding -> Conv1d -> max-pool -> linear",
        dataset=["MR"],
        metrics=["accuracy"],
        batch_size=4,
        epochs=1,
        learning_rate=1e-3,
    )


def _import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_generated_project_smoke(tmp_path: Path):
    paper = _make_paper()
    project = generate_pytorch_project(paper, output_root=str(tmp_path))
    root = Path(project.output_dir)

    # 1) structural files exist
    for rel in ["src/model.py", "src/train.py", "tests/test_smoke.py"]:
        assert (root / rel).is_file()

    # 2) try to import the generated modules
    sys.path.insert(0, str(root))
    try:
        # The generated model exports a `Model` symbol and accepts
        # (vocab_size, num_classes). We test that interface manually
        # below; full torch-driven smoke runs in test_optional_* tests.
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not installed")

        dataset_mod = _import_from_path("gen_dataset", root / "src" / "dataset.py")
        model_mod = _import_from_path("gen_model", root / "src" / "model.py")

        ds = dataset_mod.ToyTextDataset()
        model = model_mod.Model(vocab_size=ds.vocab_size, num_classes=ds.num_classes)
        import torch as _torch
        x, _ = ds[0]
        logits = model(x.unsqueeze(0))
        assert logits.shape == (1, ds.num_classes)
    finally:
        sys.path.remove(str(root))


def test_run_generated_pytest_if_available(tmp_path: Path):
    """Run the generated project's pytest file. Skipped if pytest/torch missing."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not installed")
    try:
        import pytest  # noqa: F401
    except ImportError:
        pytest.skip("pytest not installed")

    paper = _make_paper()
    project = generate_pytorch_project(paper, output_root=str(tmp_path))
    root = Path(project.output_dir)

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_smoke.py", "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        "generated tests failed.\nSTDOUT:\n"
        + result.stdout
        + "\nSTDERR:\n"
        + result.stderr
    )
