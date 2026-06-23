"""
mlsyskit.tracker
~~~~~~~~~~~~~~~~
Local experiment tracking backed by SQLite.

No servers. No accounts. No configuration.

Quick start
-----------
    from mlsyskit.tracker import Tracker

    tracker = Tracker()

    with tracker.run("my_experiment") as run:
        run.log_param(lr=0.01, max_iter=100)
        run.log(accuracy=0.91, f1=0.88)
        run.tag("baseline")

    df = tracker.compare(["my_experiment", "my_experiment_v2"])
    tracker.report(output="report.html")
"""

from mlsyskit.tracker._tracker import Tracker
from mlsyskit.tracker._run import Run

__all__ = ["Tracker", "Run"]
