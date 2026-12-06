''' Concrete reusable panels'''
from pysimed.viz.panels.base import Panel
from pysimed.viz.panels.cdf_inversion import CdfInversionPanel
from pysimed.viz.panels.cycle_clock import CycleClockPanel
from pysimed.viz.panels.ecdf_cdf import EcdfPanel
from pysimed.viz.panels.equation import EquationPanel
from pysimed.viz.panels.hist_pdf import HistPdfPanel
from pysimed.viz.panels.number_line import NumberLinePanel
from pysimed.viz.panels.msq_queue import MsqQueuePanel
from pysimed.viz.panels.queue import QueuePanel
from pysimed.viz.panels.skyline import SkylinePanel

__all__ = ['Panel', 'CdfInversionPanel', 'CycleClockPanel', 'EcdfPanel',
           'EquationPanel', 'HistPdfPanel', 'MsqQueuePanel', 'NumberLinePanel',
           'QueuePanel',
           'SkylinePanel']
