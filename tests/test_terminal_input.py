''' Tests for line-based terminal input to the Player'''
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

from pysimed.viz.panels.base import Panel
from pysimed.viz.player import Player, stdin_reader
from pysimed.viz.scene import Scene


class BlankPanel(Panel):
    ''' A panel that draws nothing, for testing the Player alone'''

    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw nothing

        Parameters:
            ax:    the Axes for this panel
            state: the state (unused)
        '''


def make_player(lines: list[str | None],
                num_steps: float = 10
               ) -> tuple[Player, list[str]]:
    ''' Build a Player wired to a fake terminal

    Parameters:
        lines:     what the terminal "types", one entry per poll; None means
                   nothing is ready
        num_steps: the last step
    Returns:
        the player and the list collecting what it prints (tuple)
    '''
    queue = list(lines)
    printed: list[str] = []
    reader: Callable[[], str | None] = lambda: queue.pop(0) if queue else None
    player = Player(Scene([BlankPanel((0, 200, 0, 200))]), lambda i: i,
                    plot_delay=-1, terminal_reader=reader,
                    print_fn=printed.append,
                    status_fn=lambda i: f'value {i * 10}')
    player.num_steps = num_steps
    player._make_ui()          # as an interactive run does at its start
    return player, printed


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


def test_enter_next_back_jump_end_quit() -> None:
    ''' Each typed command changes the step like its window key'''
    p, printed = make_player(['', 'n', 'next', 'b', 'back', 'j 7', 'jump 3',
                              'e', 'q'])
    p._poll_terminal()
    assert p.done and p.i == 10          # quit at the end after 'e'
    assert printed[0] == 'step 2 of 10   value 20'
    assert 'step 7 of 10   value 70' in printed
    assert printed[-1] == 'finished at step 10'


def test_poll_does_nothing_when_no_line_is_ready() -> None:
    ''' A poll with nothing typed leaves the player alone'''
    p, printed = make_player([None])
    p._poll_terminal()
    assert p.i == 1 and printed == [] and not p.done


def test_bad_commands_print_hints_and_do_not_move() -> None:
    ''' Unknown and malformed commands explain themselves'''
    p, printed = make_player(['jump', 'jump x', 'jump 99', 'zzz'])
    p._poll_terminal()
    assert p.i == 1
    assert "'jump' needs a step number" in printed[0]
    assert "'jump' needs a step number" in printed[1]
    assert "'jump' needs a step in [1, 10]" in printed[2]
    assert "unknown command 'zzz'" in printed[3]


def test_help_lists_the_commands() -> None:
    ''' h prints an aligned table of commands'''
    p, printed = make_player(['h'])
    p._poll_terminal()
    assert any('ENTER, n, next' in line for line in printed)
    assert any('j N, jump N' in line for line in printed)


def test_back_stops_at_step_one_and_next_finishes_at_the_end() -> None:
    ''' Stepping respects both ends of the run'''
    p, printed = make_player(['b', 'j 10', 'n'])
    p._poll_terminal()
    assert p.done and p.i == 10


def test_eof_disables_the_terminal() -> None:
    ''' Closed input stops polling without an error'''
    def reader() -> str | None:
        ''' Behave like a closed stdin'''
        raise EOFError
    p = Player(Scene([BlankPanel((0, 200, 0, 200))]), lambda i: i,
               plot_delay=-1, terminal_reader=reader)
    p._poll_terminal()
    assert p._reader is None


def test_stdin_reader_is_non_blocking(tmp_path: Any) -> None:
    ''' The real reader returns lines only when they are ready

    Parameters:
        tmp_path: pytest temporary directory
    '''
    import os
    r, w = os.pipe()
    with os.fdopen(r) as read_end:
        read = stdin_reader(read_end)
        assert read() is None                 # nothing typed: no waiting
        os.write(w, b'next\n')
        assert read() == 'next'
        assert read() is None
        os.close(w)
        with pytest.raises(EOFError):
            read()


def test_terminal_is_off_without_a_tty() -> None:
    ''' stdin that is not a terminal (as under pytest) disables it'''
    p = Player(Scene([BlankPanel((0, 200, 0, 200))]), lambda i: i,
               plot_delay=-1)
    assert p._reader is None
