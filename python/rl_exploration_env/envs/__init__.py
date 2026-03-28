from .single_uav_exploration import SingleUAVExploration

def __getattr__(name):
    if name == "MultiUAVExploration":
        from .multi_uav_exploration import MultiUAVExploration
        globals()["MultiUAVExploration"] = MultiUAVExploration
        return MultiUAVExploration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
