"""Matching compiler releases and flags for each upstream Luau format."""

# Flags below are upstream compile-time format switches for intermediate versions.
PROFILES = {
    1: ("0.510", ""),
    2: ("0.530", ""),
    3: ("0.580", ""),
    4: ("0.610", ""),
    5: ("0.640", ""),
    6: ("0.700", ""),
    7: ("0.724", "LuauCompileDuptableConstantPack2"),
    8: ("0.724", "LuauIntegerType2"),
    9: ("0.730", ""),
    10: ("0.724", "DebugLuauUserDefinedClasses"),
    11: ("0.724", "LuauEmitCallFeedback"),
    12: ("0.730", "LuauBytecodeCostModel"),
    13: ("0.744", ""),
    14: ("0.751", ""),
    100: ("0.751", "DebugLuauUserDefinedClasses"),
}
