"""Finite-state event automata and lineage tree evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventAutomaton:
    """Deterministic finite-state automaton with an absorbing event state.

    States are ``0 .. n_states - 1``, with ``event_state == n_states - 1``
    acting as the absorbing acceptance state.
    """

    name: str
    alphabet_size: int
    n_states: int
    event_state: int
    init_table: np.ndarray
    trans_table: np.ndarray

    def __post_init__(self) -> None:
        init = np.asarray(self.init_table, dtype=np.int32)
        trans = np.asarray(self.trans_table, dtype=np.int32)
        if init.shape != (self.alphabet_size,):
            raise ValueError(
                f"init_table shape {init.shape} != ({self.alphabet_size},)"
            )
        if trans.shape != (self.n_states, self.alphabet_size):
            raise ValueError(
                f"trans_table shape {trans.shape} != ({self.n_states}, {self.alphabet_size})"
            )
        if self.event_state != self.n_states - 1 or self.event_state < 1:
            raise ValueError(
                f"event_state must equal n_states - 1 >= 1, got {self.event_state}, {self.n_states}"
            )
        if np.any((init < 0) | (init >= self.n_states)):
            raise ValueError("init_table entries out of state bounds")
        if np.any((trans < 0) | (trans >= self.n_states)):
            raise ValueError("trans_table entries out of state bounds")
        if not np.all(trans[self.event_state] == self.event_state):
            raise ValueError("event_state must be absorbing in trans_table")
        object.__setattr__(self, "init_table", init)
        object.__setattr__(self, "trans_table", trans)

    def accepts_sequence(self, seq: np.ndarray | list[int]) -> bool:
        """Evaluate whether a 1D integer symbol sequence reaches event_state."""
        arr = np.asarray(seq, dtype=np.int32).ravel()
        if arr.size == 0:
            return False
        q = int(self.init_table[int(arr[0])])
        for val in arr[1:]:
            if q == self.event_state:
                return True
            q = int(self.trans_table[q, int(val)])
        return q == self.event_state


def reactivation_automaton(gap: int = 3) -> EventAutomaton:
    """Binary ``1 0{gap,} 1`` reactivation automaton."""
    if gap < 1:
        raise ValueError(f"gap must be >= 1, got {gap}")
    ret = gap + 2
    n_states = gap + 3
    init_table = np.array([0, 1], dtype=np.int32)
    trans_table = np.zeros((n_states, 2), dtype=np.int32)
    for q in range(n_states):
        if q == ret:
            trans_table[q, 0] = ret
            trans_table[q, 1] = ret
        elif q == 0:
            trans_table[q, 0] = 0
            trans_table[q, 1] = 1
        elif 1 <= q <= gap:
            trans_table[q, 0] = q + 1
            trans_table[q, 1] = 1
        else:
            trans_table[q, 0] = gap + 1
            trans_table[q, 1] = ret
    return EventAutomaton(
        name=f"reactivation(gap={gap})",
        alphabet_size=2,
        n_states=n_states,
        event_state=ret,
        init_table=init_table,
        trans_table=trans_table,
    )


def switch_automaton(
    from_val: int = 0, to_val: int = 1, alphabet_size: int = 2
) -> EventAutomaton:
    """Ordered state-switch automaton matching ``from_val ... to_val``."""
    if alphabet_size < 2:
        raise ValueError(f"alphabet_size must be >= 2, got {alphabet_size}")
    if not (0 <= from_val < alphabet_size and 0 <= to_val < alphabet_size):
        raise ValueError("from_val and to_val must be within [0, alphabet_size)")
    init_table = np.zeros(alphabet_size, dtype=np.int32)
    init_table[from_val] = 1
    trans_table = np.zeros((3, alphabet_size), dtype=np.int32)
    trans_table[0, from_val] = 1
    trans_table[1, :] = 1
    trans_table[1, to_val] = 2
    trans_table[2, :] = 2
    return EventAutomaton(
        name=f"switch({from_val}->{to_val})",
        alphabet_size=alphabet_size,
        n_states=3,
        event_state=2,
        init_table=init_table,
        trans_table=trans_table,
    )


def reversibility_automaton(
    start_val: int = 1, mid_val: int = 0, gap: int = 1, alphabet_size: int = 2
) -> EventAutomaton:
    """Reversibility automaton matching ``start_val ... mid_val{gap,} ... start_val``."""
    if gap < 1:
        raise ValueError(f"gap must be >= 1, got {gap}")
    if start_val == mid_val:
        raise ValueError("start_val and mid_val must differ")
    if not (0 <= start_val < alphabet_size and 0 <= mid_val < alphabet_size):
        raise ValueError("start_val and mid_val must be within [0, alphabet_size)")
    ret = gap + 2
    n_states = gap + 3
    init_table = np.zeros(alphabet_size, dtype=np.int32)
    init_table[start_val] = 1
    trans_table = np.zeros((n_states, alphabet_size), dtype=np.int32)
    trans_table[0, start_val] = 1
    for q in range(1, gap + 1):
        trans_table[q, :] = 1
        trans_table[q, mid_val] = q + 1
    trans_table[gap + 1, :] = 1
    trans_table[gap + 1, mid_val] = gap + 1
    trans_table[gap + 1, start_val] = ret
    trans_table[ret, :] = ret
    return EventAutomaton(
        name=f"reversibility({start_val}->{mid_val}{{{gap},}}->{start_val})",
        alphabet_size=alphabet_size,
        n_states=n_states,
        event_state=ret,
        init_table=init_table,
        trans_table=trans_table,
    )


def persistence_automaton(
    length: int = 3, target_val: int = 1, alphabet_size: int = 2
) -> EventAutomaton:
    """Dwell-persistence automaton matching ``length`` consecutive ``target_val`` frames."""
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if not (0 <= target_val < alphabet_size):
        raise ValueError("target_val must be within [0, alphabet_size)")
    if length == 1:
        init_table = np.zeros(alphabet_size, dtype=np.int32)
        init_table[target_val] = 1
        trans_table = np.zeros((2, alphabet_size), dtype=np.int32)
        trans_table[0, target_val] = 1
        trans_table[1, :] = 1
        return EventAutomaton(
            name=f"persistence(len={length},val={target_val})",
            alphabet_size=alphabet_size,
            n_states=2,
            event_state=1,
            init_table=init_table,
            trans_table=trans_table,
        )
    n_states = length + 1
    event_state = length
    init_table = np.zeros(alphabet_size, dtype=np.int32)
    init_table[target_val] = 1
    trans_table = np.zeros((n_states, alphabet_size), dtype=np.int32)
    for q in range(length):
        trans_table[q, target_val] = q + 1
    trans_table[event_state, :] = event_state
    return EventAutomaton(
        name=f"persistence(len={length},val={target_val})",
        alphabet_size=alphabet_size,
        n_states=n_states,
        event_state=event_state,
        init_table=init_table,
        trans_table=trans_table,
    )


def get_automaton(query: str, **kwargs: Any) -> EventAutomaton:
    """Factory dispatcher for CLI and Python API query specifications."""
    q = query.strip().lower()
    if q == "reactivation":
        return reactivation_automaton(gap=int(kwargs.get("gap", 3)))
    if q in ("switch", "state_switch"):
        return switch_automaton(
            from_val=int(kwargs.get("from_val", 0)),
            to_val=int(kwargs.get("to_val", 1)),
            alphabet_size=int(kwargs.get("alphabet_size", 2)),
        )
    if q == "reversibility":
        return reversibility_automaton(
            start_val=int(kwargs.get("start_val", 1)),
            mid_val=int(kwargs.get("mid_val", 0)),
            gap=int(kwargs.get("gap", 1)),
            alphabet_size=int(kwargs.get("alphabet_size", 2)),
        )
    if q in ("persistence", "dwell"):
        return persistence_automaton(
            length=int(kwargs.get("length", 3)),
            target_val=int(kwargs.get("target_val", 1)),
            alphabet_size=int(kwargs.get("alphabet_size", 2)),
        )
    raise ValueError(
        f"Unknown query {query!r}; expected one of 'reactivation', 'switch', 'reversibility', 'persistence'"
    )


def _normalize_parent_id(val: Any) -> int | None:
    """Parse optional parent_track_id, treating <0, None, or NaN as root."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        ival = int(val)
    except (TypeError, ValueError):
        return None
    if ival < 0:
        return None
    return ival


def count_lineage_events(
    tracks_df: pd.DataFrame,
    automaton: EventAutomaton,
    division_inheritance: str = "inherit",
    track_col: str = "track_id",
    parent_col: str = "parent_track_id",
    frame_col: str = "t",
    signal_col: str = "signal",
) -> dict[str, int]:
    """Count exact automaton transition events along a lineage forest.

    Note that if two non-dividing daughters or roots are evaluated, each first-time
    entry into ``automaton.event_state`` increments ``events`` by 1. Under
    ``division_inheritance="inherit"``, each daughter continues from its mother's
    last automaton state; under ``"reset"``, each daughter starts fresh via
    ``automaton.init_table``.
    """
    if division_inheritance not in ("inherit", "reset"):
        raise ValueError(
            f"division_inheritance must be 'inherit' or 'reset', got {division_inheritance!r}"
        )
    if len(tracks_df) == 0:
        return {
            "events": 0,
            "n_tracks": 0,
            "n_divisions": 0,
            "n_lineages": 0,
            "n_gaps": 0,
            "n_entries": 0,
            "n_exits": 0,
        }

    df = tracks_df.sort_values([track_col, frame_col], kind="mergesort")
    tids = df[track_col].to_numpy(dtype=np.int64)
    frames = df[frame_col].to_numpy(dtype=np.int64)
    sigs = df[signal_col].to_numpy(dtype=np.int32)
    if np.any((sigs < 0) | (sigs >= automaton.alphabet_size)):
        raise ValueError(
            f"Signals must be in [0, {automaton.alphabet_size - 1}], got min={sigs.min()}, max={sigs.max()}"
        )

    has_parent = parent_col in df.columns
    parents_raw = df[parent_col].to_numpy() if has_parent else None

    min_frame = int(frames.min())
    max_frame = int(frames.max())

    # Group contiguous slices by track_id.
    uniq_tids, start_idx, counts = np.unique(tids, return_index=True, return_counts=True)
    order = np.argsort(start_idx)
    uniq_tids = uniq_tids[order]
    start_idx = start_idx[order]
    counts = counts[order]

    track_info: dict[int, dict[str, Any]] = {}
    children_map: dict[int, list[int]] = {}
    n_gaps = 0

    for tid_val, s_i, cnt in zip(uniq_tids.tolist(), start_idx.tolist(), counts.tolist()):
        f_seq = frames[s_i : s_i + cnt]
        s_seq = sigs[s_i : s_i + cnt]
        if np.any(np.diff(f_seq) <= 0):
            raise ValueError(f"Track {tid_val} has non-strictly-increasing frames")
        n_gaps += int(np.sum(np.diff(f_seq) > 1))
        pid = _normalize_parent_id(parents_raw[s_i]) if parents_raw is not None else None
        if pid == tid_val:
            pid = None
        track_info[tid_val] = {
            "frames": f_seq,
            "signals": s_seq,
            "parent": pid,
        }
        if pid is not None:
            children_map.setdefault(pid, []).append(tid_val)

    # Validate parents exist and parent ends strictly before daughter starts.
    roots: list[int] = []
    for tid_val, info in track_info.items():
        pid = info["parent"]
        if pid is not None and pid not in track_info:
            pid = None
            info["parent"] = None
        if pid is None:
            roots.append(tid_val)

    events = 0
    n_divisions = 0
    n_entries = 0
    n_exits = 0
    end_states: dict[int, int] = {}
    ev_s = automaton.event_state

    # Traverse lineage forest in topological order (BFS/stack from roots).
    stack: list[tuple[int, int | None]] = [(rid, None) for rid in sorted(roots)]
    visited: set[int] = set()

    while stack:
        tid_val, parent_q = stack.pop()
        if tid_val in visited:
            raise ValueError(f"Cycle detected in lineage forest at track {tid_val}")
        visited.add(tid_val)

        info = track_info[tid_val]
        f_seq = info["frames"]
        s_seq = info["signals"]

        if parent_q is None:
            if int(f_seq[0]) > min_frame:
                n_entries += 1
            q = int(automaton.init_table[int(s_seq[0])])
            if q == ev_s:
                events += 1
        else:
            if division_inheritance == "inherit":
                q_next = int(automaton.trans_table[parent_q, int(s_seq[0])])
                if parent_q != ev_s and q_next == ev_s:
                    events += 1
                q = q_next
            else:
                q = int(automaton.init_table[int(s_seq[0])])
                if q == ev_s:
                    events += 1

        for s_val in s_seq[1:]:
            q_next = int(automaton.trans_table[q, int(s_val)])
            if q != ev_s and q_next == ev_s:
                events += 1
            q = q_next

        end_states[tid_val] = q
        kids = children_map.get(tid_val, [])
        if len(kids) > 0:
            if len(kids) == 2:
                n_divisions += 1
            for kid in kids:
                if int(track_info[kid]["frames"][0]) <= int(f_seq[-1]):
                    raise ValueError(
                        f"Child track {kid} starts at {track_info[kid]['frames'][0]} "
                        f"<= parent {tid_val} end {f_seq[-1]}"
                    )
                stack.append((kid, q))
        else:
            if int(f_seq[-1]) < max_frame:
                n_exits += 1

    if len(visited) != len(track_info):
        raise ValueError("Disconnected cycle in track_id/parent_track_id lineage")

    return {
        "events": int(events),
        "n_tracks": int(len(track_info)),
        "n_divisions": int(n_divisions),
        "n_lineages": int(len(roots)),
        "n_gaps": int(n_gaps),
        "n_entries": int(n_entries),
        "n_exits": int(n_exits),
    }
