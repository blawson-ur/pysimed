''' Player: drives a Scene through numbered steps

Modes are interactive (keys pressed in the plot window), timed, or
final-step-only, selected by plot_delay (-1, > 0, 0) as in the R package.
'''
from __future__ import annotations

import math
import os
import select
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

from pysimed.viz.scene import BaseScene

FOOTER: list[tuple[str, str]] = [
    ('←', 'back'), ('→', 'next'), ('j', 'jump'), ('e', 'end'),
    ('h', 'help'), ('q', 'quit'),
]
HELP_ROWS: list[tuple[str, str]] = [
    ('ENTER, space, n, →', 'next step'),
    ('←, b, backspace',    'previous step'),
    ('j',                       'jump to a step (type the number, ENTER)'),
    ('e',                       'go to the end of the current period'),
    ('h, ?',                    'show or hide this help'),
    ('q',                       'quit'),
]
TERMINAL_ROWS: list[tuple[str, str]] = [
    ('ENTER, n, next',  'next step'),
    ('b, back',         'previous step'),
    ('j N, jump N',     'jump to step N'),
    ('e, end',          'go to the end of the current period'),
    ('h, help, ?',      'show this help'),
    ('q, quit',         'quit'),
]
TERMINAL_KEYS: dict[str, str] = {
    'n': 'right', 'next': 'right', 'b': 'left', 'back': 'left',
    'e': 'e', 'end': 'e', 'q': 'q', 'quit': 'q',
}


################################################################################
def stdin_reader(stdin: Any) -> Callable[[], str | None]:
    ''' Make a non-blocking reader of complete lines from a terminal

    The reader never waits: it returns a line only if one has already been
    typed and ended with ENTER, so no read is ever left pending.

    Parameters:
        stdin: a file object backed by a terminal (e.g., sys.stdin)
    Returns:
        a function returning the next line without its newline, or None if
        no line is ready; it raises EOFError when the input is closed
        (callable)
    '''
    def read() -> str | None:
        ''' Return a typed line if one is ready

        Returns:
            the line without its newline, or None if nothing is ready
            (str or None)
        '''
        ready, _, _ = select.select([stdin], [], [], 0)
        if not ready:
            return None
        line = stdin.readline()
        if line == '':
            raise EOFError
        return line.rstrip('\n')
    return read


@dataclass(frozen=True)
class Command:
    ''' An extra key a function can register with the player

    Parameters:
        key:         the key that triggers the command
        label:       a short description, shown in the legend
        fn:          called with the current step; may return status text
        description: a longer explanation, shown in the help table
    '''
    key:         str
    label:       str
    fn:          Callable[[int], str | None]
    description: str = ''


class Player:
    ''' Step a Scene using frame_fn(step) -> state

    plot_delay > 0 auto-advances (seconds), -1 reads keys pressed in the
    plot window, and 0 draws only the final step. In interactive mode the
    window shows a status line and a legend of keys (h for help).

    Parameters:
        scene:           the scene to render into
        frame_fn:        maps a 1-based step number to the state the panels
                         read
        plot_delay:      seconds between frames, -1 for interactive, 0 for
                         final
        period:          length of the cycle; 'e' runs to the next multiple of
                         it
        commands:        extra keys supplied by the calling function
        status_fn:       maps the step to extra text for the status line
        key_source:      scripted keys used instead of the window (for tests)
        terminal:        also accept commands typed in the terminal, each
                         ended with ENTER; used only when stdin is a terminal
        terminal_reader: replaces the terminal reader (for tests)
        print_fn:        writes terminal messages (replaceable for tests)
        step_cap:        the most steps the user may reach, even when
                         num_steps is unbounded
        show_counter:    show the step counter (e.g., 21/100) in the upper
                         right corner of the window
        announce:        print "step k ..." in the terminal at each step
        end_fn:          for a run whose length is not known in advance:
                         called when the user asks for the end; it finishes
                         the run and returns the last step
        jump_fn:         maps the number a user types after "jump" to a step;
                         raises ValueError with a message if it cannot (used
                         when "jump N" does not mean step N)
        jump_label:      what the jump number counts (e.g., "step")
        terminal_commands: extra commands typed in the terminal that take a
                         rest-of-the-line argument, as name -> (usage, help
                         text, function of the argument text)
    '''

    ############################################################################
    def __init__(self,
                 scene:           BaseScene,
                 frame_fn:        Callable[[int], Any],
                 *,
                 plot_delay:      float = -1,
                 period:          int = 1,
                 commands:        Sequence[Command] = (),
                 status_fn:       Callable[[int], str] | None = None,
                 key_source:      Iterable[str] | None = None,
                 terminal:        bool = True,
                 terminal_reader: Callable[[], str | None] | None = None,
                 print_fn:        Callable[[str], None] = print,
                 step_cap:        float = math.inf,
                 show_counter:    bool = True,
                 announce:        bool = True,
                 end_fn:          Callable[[], int] | None = None,
                 jump_fn:         Callable[[int], int] | None = None,
                 jump_label:      str = 'step',
                 terminal_commands: dict[str, tuple[str, str,
                                                    Callable[[str], None]]]
                                    | None = None
                ) -> None:
        self.scene:      BaseScene = scene
        self.frame_fn:   Callable[[int], Any] = frame_fn
        self.plot_delay: float = plot_delay
        self.period:     int = period
        self.commands:   dict[str, Command] = {c.key: c for c in commands}
        self.status_fn:  Callable[[int], str] | None = status_fn
        self.key_source: Iterable[str] | None = key_source
        self.step_cap:   float = step_cap
        self.show_counter: bool = show_counter
        self.announce:   bool = announce
        self.end_fn:     Callable[[], int] | None = end_fn
        self.jump_fn:    Callable[[int], int] | None = jump_fn
        self.jump_label: str = jump_label
        self.terminal_commands: dict[
            str, tuple[str, str, Callable[[str], None]]] \
            = dict(terminal_commands or {})
        self.i:          int = 1
        self.num_steps:  float = math.inf
        self.done:       bool = False
        self._jumping:   bool = False
        self._buffer:    str = ''
        self._message:   str = ''
        self._cursor_on: bool = True
        self._blinking:  bool = False
        self._help_visible: bool = False
        self._cids:      list[int] = []
        self._timer:     Any = None
        self._poll_timer: Any = None
        self._print:     Callable[[str], None] = print_fn
        self._printed:   tuple[int, bool] | None = None
        self._reader:    Callable[[], str | None] | None = None
        if key_source is None and terminal:
            if terminal_reader is not None:
                self._reader = terminal_reader
            elif os.name != 'nt' and sys.stdin is not None \
                    and sys.stdin.isatty():
                self._reader = stdin_reader(sys.stdin)

    ############################################################################
    def say(self, text: str) -> None:
        ''' Print a message where the player prints its own

        Parameters:
            text: the message
        '''
        self._print(text)

    ############################################################################
    def _limit(self) -> float:
        ''' The last step the user may reach (float)'''
        return min(self.num_steps, self.step_cap)

    # -- key handling (no GUI needed, so it can be tested directly) ----
    ############################################################################
    def handle_key(self, key: str) -> None:
        ''' React to one key press and redraw

        Parameters:
            key: the matplotlib key name, e.g., 'enter', 'left', 'j', '7'
        '''
        self._cursor_on = True            # solid while the user types
        if self._help_visible and key not in ('h', '?', 'shift+/'):
            self._help_visible = False
            if key == 'escape':
                self._redraw()
                return
        if self._jumping:
            self._handle_jump_key(key)
        elif key in ('enter', ' ', 'right', 'n'):
            if self.i >= self._limit():
                self.done = True
            else:
                self.i += 1
        elif key in ('left', 'b', 'backspace'):
            self.i = max(1, self.i - 1)
        elif key == 'q':
            self.done = True
        elif key == 'e':
            if self.end_fn is not None:
                self.num_steps = self.end_fn()
                self.i = int(self._limit())
            elif math.isinf(self.num_steps):
                self.i = int(min(self.period * math.ceil(self.i / self.period),
                                 self._limit()))
            else:
                self.i = int(self._limit())
        elif key == 'j':
            self._jumping, self._buffer = True, ''
        elif key in ('h', '?', 'shift+/'):
            self._help_visible = not self._help_visible
        elif key in self.commands:
            self._message = self.commands[key].fn(self.i) or ''
        self._redraw()
        self._announce()

    ############################################################################
    def _handle_jump_key(self, key: str) -> None:
        ''' Collect the digits of a jump target

        Parameters:
            key: the matplotlib key name
        '''
        if key.isdigit() and len(key) == 1:
            self._buffer += key
        elif key == 'backspace':
            self._buffer = self._buffer[:-1]
        elif key == 'escape':
            self._jumping = False
        elif key == 'enter':
            target = int(self._buffer) if self._buffer else 0
            if self.jump_fn is not None:
                try:
                    self.i = self.jump_fn(target)
                    self._jumping, self._message = False, ''
                except ValueError as err:
                    self._message, self._buffer = str(err), ''
            elif 1 <= target <= self._limit():
                self.i, self._jumping, self._message = target, False, ''
            else:
                self._message = f'step must be in [1, {self._limit()}]'
                self._buffer = ''

    # -- terminal input (line-based) -----------------------------------
    ############################################################################
    def _detail_text(self) -> str:
        ''' The function's extra status text for this step (str)'''
        return self.status_fn(self.i) if self.status_fn else ''

    ############################################################################
    def _counter_text(self) -> str:
        ''' The step counter, e.g., "21/100" (or "21" if unbounded) (str)'''
        if math.isinf(self.num_steps):
            return f'{self.i}'
        return f'{self.i}/{int(self.num_steps)}'

    ############################################################################
    def _status_text(self) -> str:
        ''' The status as plain text, for the terminal (str)'''
        of = '' if math.isinf(self.num_steps) else f' of {int(self.num_steps)}'
        return f'step {self.i}{of}   {self._detail_text()}'.rstrip()

    ############################################################################
    def _announce(self) -> None:
        ''' Report a change of step (or finishing) in the terminal'''
        if (not self.announce or self._reader is None
                or self._printed == (self.i, self.done)):
            return
        self._printed = (self.i, self.done)
        self._print(f'finished at step {self.i}' if self.done
                    else self._status_text())

    ############################################################################
    def jump_to(self, target: int) -> None:
        ''' Go straight to a step, as the terminal's "jump N" does

        Parameters:
            target: the step to show, in [1, num_steps] (or what jump_fn
                    accepts)
        '''
        if self.jump_fn is not None:
            try:
                self.i = self.jump_fn(target)
            except ValueError as err:
                self._print(str(err))
                return
            self._jumping, self._message = False, ''
            self._redraw()
            self._announce()
        elif 1 <= target <= self._limit():
            self.i, self._jumping, self._message = target, False, ''
            self._redraw()
            self._announce()
        else:
            self._print(f"'jump' needs a step in [1, {self._limit()}]")

    ############################################################################
    def handle_terminal(self, line: str) -> None:
        ''' React to one typed line (a command followed by ENTER)

        Parameters:
            line: the text typed in the terminal, without the newline
        '''
        words = line.strip().lower().split()
        cmd = words[0] if words else 'next'
        if cmd in TERMINAL_KEYS:
            self.handle_key(TERMINAL_KEYS[cmd])
        elif not words:
            self.handle_key('right')
        elif cmd in ('j', 'jump'):
            try:
                self.jump_to(int(words[1]))
            except (IndexError, ValueError):
                self._print("'jump' needs a step number (e.g., 'jump 5')")
        elif cmd in self.terminal_commands:
            self.terminal_commands[cmd][2](line.strip()[len(cmd):].strip())
        elif cmd in ('h', 'help', '?'):
            rows = TERMINAL_ROWS[:4] + [
                (usage, text) for usage, text, _
                in self.terminal_commands.values()] + TERMINAL_ROWS[4:]
            width = max(len(k) for k, _ in rows)
            for key, text in rows:
                self._print(f'    {key:<{width}}   {text}')
        else:
            self._print(f"unknown command '{line.strip()}'; "
                        "type 'h' for help")
        if self.done:
            self.scene.fig.canvas.stop_event_loop()

    ############################################################################
    def _poll_terminal(self) -> None:
        ''' Timer callback: handle every line typed since the last poll'''
        while self._reader is not None and not self.done:
            try:
                line = self._reader()
            except EOFError:
                self._reader = None
                break
            if line is None:
                break
            self.handle_terminal(line)

    # -- on-figure interface -------------------------------------------
    ############################################################################
    def _make_ui(self) -> None:
        ''' Create the status line, key legend, cursor and help table'''
        fig = self.scene.fig
        canvas = fig.canvas
        # matplotlib's default keymap would grab h, l, s, f, ... so remove it
        manager = getattr(canvas, 'manager', None)
        handler_id = getattr(manager, 'key_press_handler_id', None)
        if handler_id is not None:
            canvas.mpl_disconnect(handler_id)
        self._cids = [
            canvas.mpl_connect('key_press_event', self._on_key),
            canvas.mpl_connect('close_event', self._on_close),
            canvas.mpl_connect('resize_event', self._on_resize),
        ]
        self._footer: list[tuple[Text, Text]] = []
        entries = FOOTER[:4] + [(c.key, c.label)
                                for c in self.commands.values()] + FOOTER[4:]
        for key, label in entries:
            cap = fig.text(0, self._footer_y(), key, ha='left', va='bottom',
                           fontweight='bold', color='0.1',
                           bbox=dict(boxstyle='round,pad=0.25',
                                     facecolor='0.92', edgecolor='0.45',
                                     linewidth=0.8))
            desc = fig.text(0, self._footer_y(), label, ha='left', va='bottom',
                            color='0.35')
            self._footer.append((cap, desc))
        sy = self._status_y()
        self._counter = fig.text(0.985, self._counter_y(), '', ha='right',
                                 va='top', color='0.2')
        self._status = fig.text(0.5, sy, '', ha='left', va='bottom',
                                color='0.2')
        self._cursor = fig.text(0.5, sy, '█', ha='left', va='bottom',
                                color='black', visible=False)
        self._tail = fig.text(0.5, sy, '', ha='left', va='bottom',
                              color='0.2', visible=False)
        rows = HELP_ROWS[:4] + [(c.key, c.description or c.label)
                                for c in self.commands.values()] \
            + HELP_ROWS[4:]
        self._help_box = FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0',
                                        transform=fig.transFigure,
                                        facecolor='white', edgecolor='0.4',
                                        zorder=19, visible=False)
        fig.add_artist(self._help_box)
        self._help_keys = fig.text(0, 0, '\n'.join(k for k, _ in rows),
                                   ha='left', va='top', fontweight='bold',
                                   linespacing=1.7, zorder=20, visible=False)
        self._help_desc = fig.text(0, 0, '\n'.join(d for _, d in rows),
                                   ha='left', va='top', linespacing=1.7,
                                   zorder=20, visible=False)
        self._timer = canvas.new_timer(interval=530)
        self._timer.add_callback(self._blink)
        if self._reader is not None:
            self._poll_timer = canvas.new_timer(interval=100)
            self._poll_timer.add_callback(self._poll_terminal)

    ############################################################################
    def _redraw(self) -> None:
        ''' Render the current step and refresh the on-figure texts'''
        self.scene.render(self.frame_fn(self.i))
        tail = ''
        if self._jumping and not self.done:
            text = f'jump to {self.jump_label}: {self._buffer}'
            tail = f'   (ENTER go, ESC cancel)  {self._message}'
        elif self.done:
            text = ''
        else:
            text = f'{self._detail_text()}   {self._message}'.strip()
        self._counter.set_text(self._counter_text()
                               if self.show_counter else '')
        self._status.set_text(text)
        self._tail.set_text(tail)
        self._sync_blink()
        self._rescale()
        self.scene.fig.canvas.draw_idle()

    ############################################################################
    def _sync_blink(self) -> None:
        ''' Run the cursor timer only while a jump number is being typed'''
        want = self._jumping and not self.done
        if want and not self._blinking:
            self._timer.start()
        elif not want and self._blinking:
            self._timer.stop()
        self._blinking = want

    ############################################################################
    def _blink(self) -> None:
        ''' Timer callback: toggle the visibility of the input cursor'''
        if not self._blinking:
            return
        self._cursor_on = not self._cursor_on
        self._cursor.set_visible(self._cursor_on)
        self.scene.fig.canvas.draw_idle()

    ############################################################################
    def _rescale(self) -> None:
        ''' Scale the on-figure texts with the window and lay them out'''
        s = self.scene.scale
        for t in (self._counter, self._status, self._cursor, self._tail):
            t.set_fontsize(9 * s)
        for cap, desc in self._footer:
            cap.set_fontsize(9 * s)
            desc.set_fontsize(9 * s)
        for t in (self._help_keys, self._help_desc):
            t.set_fontsize(9 * s)
        self._counter.set_position((0.985, self._counter_y()))
        self._layout_status()
        self._layout_footer()
        self._layout_help()

    ############################################################################
    def _status_y(self) -> float:
        ''' Height of the status line, as a fraction of the figure (float)'''
        return self.scene.inches(self.scene.STATUS_IN)

    ############################################################################
    def _footer_y(self) -> float:
        ''' Height of the key legend, as a fraction of the figure (float)'''
        return self.scene.inches(self.scene.FOOTER_IN)

    ############################################################################
    def _counter_y(self) -> float:
        ''' Height of the corner counter, as a fraction of the figure'''
        return 1 - self.scene.inches(self.scene.COUNTER_IN)

    ############################################################################
    def _renderer(self) -> Any:
        ''' Return a renderer for measuring text (Agg-based canvases)'''
        canvas = self.scene.fig.canvas
        return canvas.get_renderer() if hasattr(canvas, 'get_renderer') \
            else cast(Any, self.scene.fig)._get_renderer()

    ############################################################################
    def _fig_px(self) -> tuple[float, float]:
        ''' Figure size in display pixels (tuple of width and height)'''
        fig = self.scene.fig
        return fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi

    ############################################################################
    def _layout_status(self) -> None:
        ''' Center the status text; reserve room for the blinking cursor'''
        r = self._renderer()
        fig_px = self._fig_px()[0]
        jumping = self._blinking
        self._cursor.set_visible(True)          # measuring needs visibility
        self._tail.set_visible(True)
        w_text = self._status.get_window_extent(r).width
        w_cur = self._cursor.get_window_extent(r).width if jumping else 0
        w_tail = self._tail.get_window_extent(r).width if jumping else 0
        x = (fig_px - (w_text + w_cur + w_tail)) / 2
        self._status.set_position((x / fig_px, self._status_y()))
        self._cursor.set_position(((x + w_text) / fig_px, self._status_y()))
        sy = self._status_y()
        self._tail.set_position(((x + w_text + w_cur) / fig_px, sy))
        self._cursor.set_visible(jumping and self._cursor_on)
        self._tail.set_visible(jumping)

    ############################################################################
    def _layout_footer(self) -> None:
        ''' Place the key caps and their descriptions in one centered row'''
        fig, r = self.scene.fig, self._renderer()
        fig_px = self._fig_px()[0]
        size = cast(float, self._footer[0][0].get_fontsize()) * fig.dpi / 72
        pad, gap = 0.25 * size, 2.0 * size
        cap_w = [c.get_window_extent(r).width + 2 * pad
                 for c, _ in self._footer]
        desc_w = [d.get_window_extent(r).width for _, d in self._footer]
        total = sum(cap_w) + sum(desc_w) \
            + (len(self._footer) - 1) * gap + len(self._footer) * pad
        x = (fig_px - total) / 2
        for (cap, desc), cw, dw in zip(self._footer, cap_w, desc_w):
            cap.set_position(((x + pad) / fig_px, self._footer_y()))
            x += cw + pad
            desc.set_position((x / fig_px, self._footer_y()))
            x += dw + gap
        for cap, desc in self._footer:
            cap.set_visible(not self.done)
            desc.set_visible(not self.done)

    ############################################################################
    def _layout_help(self) -> None:
        ''' Center the two-column help table inside a box'''
        fig, r = self.scene.fig, self._renderer()
        show = self._help_visible
        for a in (self._help_box, self._help_keys, self._help_desc):
            a.set_visible(show)
        if not show:
            return
        fig_w, fig_h = self._fig_px()
        kb = self._help_keys.get_window_extent(r)
        db = self._help_desc.get_window_extent(r)
        pad = 0.9 * cast(float, self._help_keys.get_fontsize()) * fig.dpi / 72
        gap = 2 * pad
        w = kb.width + gap + db.width
        h = max(kb.height, db.height)
        left, top = (fig_w - w) / 2, (fig_h + h) / 2
        self._help_keys.set_position((left / fig_w, top / fig_h))
        self._help_desc.set_position(((left + kb.width + gap) / fig_w,
                                      top / fig_h))
        self._help_box.set_bounds((left - pad) / fig_w,
                                  (top - h - pad) / fig_h,
                                  (w + 2 * pad) / fig_w,
                                  (h + 2 * pad) / fig_h)

    # -- event plumbing ------------------------------------------------
    ############################################################################
    def _on_key(self, event: Any) -> None:
        ''' matplotlib key callback

        Parameters:
            event: the key_press_event
        '''
        if event.key is not None:
            self.handle_key(event.key)
        if self.done:
            self.scene.fig.canvas.stop_event_loop()

    ############################################################################
    def _on_close(self, _event: Any) -> None:
        ''' matplotlib close callback; treat closing the window as quit

        Parameters:
            _event: the close_event (unused)
        '''
        self.done = True
        self._timer.stop()
        if self._poll_timer is not None:
            self._poll_timer.stop()
        self._blinking = False

    ############################################################################
    def _on_resize(self, _event: Any) -> None:
        ''' Keep the on-figure texts proportional after a resize

        Parameters:
            _event: the resize_event (unused)
        '''
        self._rescale()

    # -- running -------------------------------------------------------
    ############################################################################
    def run(self, num_steps: float) -> int:
        ''' Animate steps 1..num_steps

        Parameters:
            num_steps: last step to show; math.inf runs until the user quits
        Returns:
            the last step that was showing (int)
        '''
        self.num_steps = num_steps
        if self.plot_delay == 0:
            self.i = int(num_steps)
            plt.show(block=False)
            self.scene.render(self.frame_fn(self.i))
            return self.i
        if self.plot_delay > 0:
            return self._run_timed()
        return self._run_interactive()

    ############################################################################
    def _run_timed(self) -> int:
        ''' Show each step for plot_delay seconds

        The last step may become known only while running (see end_fn), so
        the limit is checked after each step is drawn.

        Returns:
            the last step shown (int)
        '''
        plt.show(block=False)
        plt.pause(0.1)    # a new window needs longer than 1 ms to come up
        self.i = 1
        while True:
            if not self.scene.is_open():
                return self.i - 1
            self.scene.render(self.frame_fn(self.i))
            if self.i >= self._limit():
                return self.i
            plt.pause(self.plot_delay)
            self.i += 1

    ############################################################################
    def _run_interactive(self) -> int:
        ''' Show the window and handle keys until the user finishes

        Returns:
            the last step that was showing (int)
        '''
        self._make_ui()
        if self.key_source is None:
            plt.show(block=False)
        if self._reader is not None and self.key_source is None:
            self._print("Interactive plot: press ENTER here (or \u2192 in the "
                        "window) for the next step; 'b' back, 'j N' jump, "
                        "'e' end, 'h' help, 'q' quit.")
            if self._poll_timer is not None:
                self._poll_timer.start()
        try:
            self._redraw()
            self._announce()
            if self.key_source is None:
                self.scene.fig.canvas.draw()
                plt.pause(0.1)    # a new window needs longer than 1 ms
                while not self.done and self.scene.is_open():
                    self.scene.fig.canvas.start_event_loop(0.25)
            else:
                for key in self.key_source:
                    self.handle_key(key)
                    if self.done:
                        break
        finally:
            # however the run ends (even by Ctrl-C or an error), stop the
            # timers: a poll left running would go on reading what is typed
            # in the terminal, even for the next window, and answer from
            # this window's simulation
            self._timer.stop()
            if self._poll_timer is not None:
                self._poll_timer.stop()
            self._blinking = False
            self.done = True
        if self.scene.is_open():
            for cid in self._cids:
                self.scene.fig.canvas.mpl_disconnect(cid)
            self._redraw()
        return self.i
