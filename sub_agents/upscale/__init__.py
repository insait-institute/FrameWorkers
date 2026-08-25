"""Video super-resolution stage for the sub_agents pipeline.

Self-contained (own env loading, like the ARK video stage): no Director / Assistant /
Workspace coupling. ``agent.run(video_path, ...)`` upscales one mp4 (480p → HD)
and returns the written path. See ``agent.py`` for the backend choices and the
self-host HTTP contract.
"""
from . import agent  # noqa: F401
