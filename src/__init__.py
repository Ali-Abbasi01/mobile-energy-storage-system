# ==========================================
# MES Resilience Project - Top Level Package
# ==========================================

# Expose key classes for easier imports

try:
    from .grid.network import DistributionGrid
    from .transport.road_graph import TransportGraph
    from .gnn.architecture import ResilienceGNN
except ImportError:
    # This allows you to run setup scripts without having the full codebase ready
    pass

# metadata
__version__ = "1.0.0"
__author__ = "Your Name"