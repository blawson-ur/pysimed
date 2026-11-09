''' Enumerations for the event calendars of the queueing models (ssq and msq)'''
from enum import Enum


# enums plus corresponding globals for the calendar dict
class CalendarEnum(Enum):
    ARRIVAL = "arrival"  # dict key
    SERVER  = "server"   # dict key
    TIME    = 0          # list index
    STATUS  = 1          # list index

ARRIVAL = CalendarEnum.ARRIVAL
SERVER  = CalendarEnum.SERVER
TIME    = CalendarEnum.TIME.value
STATUS  = CalendarEnum.STATUS.value


# whether new arrivals are allowed (note: the opposite numbering of R's state,
# where 1 means arrivals are allowed)
class ArrivalStatus(Enum):
    OPEN   = 0
    CLOSED = 1

OPEN   = ArrivalStatus.OPEN
CLOSED = ArrivalStatus.CLOSED


class ServerStatus(Enum):
    IDLE = 0
    BUSY = 1

IDLE = ServerStatus.IDLE
BUSY = ServerStatus.BUSY
