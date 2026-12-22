"""
Experimental parts of eregion, still being tested.

Anything in this package may change or be removed without notice. It currently holds the
redesigned TaskResult, which tasks are being migrated to one at a time; see the design notes in
docs/design/task_result_redesign.md. Importing it emits an `ExperimentalWarning` once.
"""
import warnings


class ExperimentalWarning(UserWarning):
    """
    Warns that an experimental part of eregion, which may change without notice, is in use.
    """


warnings.warn(
    "eregion.experimental is experimental and may change without notice.",
    ExperimentalWarning,
)
