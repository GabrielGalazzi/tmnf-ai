"""Message tags shared with plugin/TMRLBridge.as. Keep both files in sync."""

from enum import IntEnum

PROTOCOL_VERSION = 2  # 2 added C_SAVE_SLOT / C_REWIND_SLOT
MIN_PROTOCOL_VERSION = 1  # older plugins still work, without the slots
DEFAULT_PORT = 8478
STEER_FULL = 65536  # C_SET_STEER range is [-STEER_FULL, STEER_FULL], negative = left (TMInterface)


class Msg(IntEnum):
    # plugin -> Python
    S_HELLO = 1
    S_STEP = 2
    S_RESPONSE = 3

    # Python -> plugin
    C_CONTINUE = 10
    C_SET_INPUTS = 11
    C_SET_STEER = 12
    C_SET_SPEED = 13
    C_SET_STEP_PERIOD = 14
    C_SET_TIMEOUT = 15
    C_EXECUTE = 16
    C_GET_STATE = 17
    C_SAVE_STATE = 18
    C_REWIND = 19
    C_GIVE_UP = 20
    C_GET_MAP = 21
    C_TOGGLE_UI = 22
    C_DISCONNECT = 23
    C_PING = 24
    C_SAVE_SLOT = 25  # protocol 2: keep a savestate inside the game
    C_REWIND_SLOT = 26


class GameState(IntEnum):
    """Subset of TM::GameState values reported by the plugin."""

    START_UP = 16
    MENUS = 32
    LOCAL_EDITOR = 256
    LOCAL_RACE = 512
    LOCAL_RACE_END_DIALOG = 1024
