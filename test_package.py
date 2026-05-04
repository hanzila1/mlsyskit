"""
Smoke tests for the mlsyskit package skeleton.
These run on every push via CI and confirm the package is importable.
"""


def test_package_imports():
    import mlsyskit
    assert mlsyskit.__version__ == "0.1.0"


def test_module_stubs_importable():
    from mlsyskit import tracker, data, monitor, features, cards  # noqa: F401


def test_version_is_string():
    import mlsyskit
    assert isinstance(mlsyskit.__version__, str)
    parts = mlsyskit.__version__.split(".")
    assert len(parts) == 3
