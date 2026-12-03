''' Tests for what a Player offers a simulation of unknown length'''
from __future__ import annotations

import math
from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

from pysimed.viz.panels.base import Panel
from pysimed.viz.player import Player
from pysimed.viz.scene import Scene


class BlankPanel(Panel):
    ''' A panel that draws nothing, for testing the Player alone'''

    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw nothing

        Parameters:
            ax:    the Axes for this panel
            state: the state (unused)
        '''


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


################################################################################
def make_player(**kwargs: Any) -> tuple[Player, list[str]]:
    ''' A Player of unknown length, on a blank scene, printing to a list

    Parameters:
        kwargs: more arguments for Player
    Returns:
        the player and what it prints (tuple)
    '''
    printed: list[str] = []
    player = Player(Scene([BlankPanel((0, 200, 0, 200))]), lambda i: i,
                    plot_delay=-1, terminal=False, print_fn=printed.append,
                    **kwargs)
    player._make_ui()
    return player, printed


################################################################################
def test_e_asks_end_fn_for_the_last_step() -> None:
    ''' With a run of unknown length, "e" finishes it and goes to its end'''
    player, _ = make_player(end_fn=lambda: 17)
    player.handle_key('e')
    assert player.i == 17 and player.num_steps == 17


################################################################################
def test_jump_fn_turns_a_number_into_a_step() -> None:
    ''' "j N" can mean something other than step N, in the window...'''
    player, printed = make_player(jump_fn=lambda n: 2 * n, jump_label='job')
    for key in ('j', '4', 'enter'):
        player.handle_key(key)
    assert player.i == 8
    player.handle_key('j')
    assert 'jump to job' in player._status.get_text()


################################################################################
def test_a_refused_jump_is_reported() -> None:
    ''' ...and a jump_fn that refuses leaves the step as it was'''
    def refuse(n: int) -> int:
        ''' Refuse every jump'''
        raise ValueError(f'no job {n}')
    player, printed = make_player(jump_fn=refuse)
    for key in ('j', '3', 'enter'):
        player.handle_key(key)
    assert player.i == 1 and 'no job 3' in player._message
    player.handle_terminal('jump 5')
    assert printed[-1] == 'no job 5' and player.i == 1


################################################################################
def test_the_terminal_jump_uses_jump_fn() -> None:
    ''' "jump N" typed in the terminal goes through jump_fn too'''
    player, printed = make_player(jump_fn=lambda n: n + 1)
    player.handle_terminal('jump 6')
    assert player.i == 7


################################################################################
def test_a_terminal_command_gets_the_rest_of_the_line() -> None:
    ''' "job 12" calls the command with "12"; help lists it'''
    got: list[str] = []
    player, printed = make_player(terminal_commands={
        'job': ('job N', 'show a job', got.append)})
    player.handle_terminal('job 12')
    player.handle_terminal('JOB  7 ')
    player.handle_terminal('job')
    assert got == ['12', '7', '']
    player.handle_terminal('h')
    assert any(line.strip().startswith('job N') and 'show a job' in line
               for line in printed)


################################################################################
def test_say_prints_where_the_player_prints() -> None:
    ''' Commands print through the player'''
    player, printed = make_player()
    player.say('hello')
    assert printed == ['hello']


################################################################################
def test_a_timed_run_follows_a_limit_found_while_running() -> None:
    ''' The last step may become known while the steps are being shown'''
    shown: list[int] = []
    holder: list[Player] = []

    def frame(i: int) -> int:
        ''' Show step i; the run turns out to end at 5'''
        shown.append(i)
        if i == 5:
            holder[0].num_steps = 5
        return i

    player = Player(Scene([BlankPanel((0, 200, 0, 200))]), frame,
                    plot_delay=0.001, terminal=False)
    holder.append(player)
    assert player.run(math.inf) == 5
    assert shown == [1, 2, 3, 4, 5]
