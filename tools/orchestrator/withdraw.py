"""Close a ticket for good (``withdraw``): nothing runs, re-runs or reissues it again.

``release`` frees a task to run again and ``move-cancel`` closes one move; neither stops a task
whose planner handler already reissued it. ``withdraw`` records status ``withdrawn`` with a
reason in the code state and in every stage record, and cancels every open move of the task.
Nothing is deleted: histories and move rows stay, the ops ledger gets a ``withdrawn`` row.
Only the owner reopens a withdrawn task, by hand.
"""

from __future__ import annotations

import contextlib

from tools.orchestrator import moves, stages, state
from tools.orchestrator.config import Config


def withdraw(cfg: Config, task_id: str, by: str, reason: str) -> list[str]:
    """Withdraw ``task_id``; return the ids of the moves it cancelled.

    Raises :class:`state.BusyError` while a run of the task holds its lock (stop the run first).
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(state.run_lock(cfg, task_id))
        for s in cfg.stages:
            stack.enter_context(state.task_lock(cfg, f"{s.name}-{task_id}"))
        why = f"withdrawn by {by}: {reason}"
        state.State(cfg).withdraw(task_id, why)
        for s in cfg.stages:
            stages.StageState(cfg, s.name).set(task_id, stages.WITHDRAWN, why)
    cancelled = []
    for move in moves.open_for_task(cfg, task_id):
        moves.cancel(cfg, move["id"], f"task {task_id} withdrawn: {reason}", by)
        cancelled.append(move["id"])
    state.ops_log(cfg, task_id, "withdrawn", why, by=by, cancelled=cancelled)
    return cancelled
