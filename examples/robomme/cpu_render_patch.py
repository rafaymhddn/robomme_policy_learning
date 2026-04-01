"""CPU rendering patch for SAPIEN on lmgpu (no Vulkan GPU support).
Import this BEFORE any mani_skill/sapien imports.

Forces render_backend="sapien_cpu" so SAPIEN uses lavapipe (mesa software Vulkan).
"""
import os
os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"

# Monkey-patch parse_sim_and_render_backend to force CPU rendering
import mani_skill.envs.utils.system.backend as _backend
import mani_skill.envs.sapien_env as _sapien_env

_orig_parse = _backend.parse_sim_and_render_backend

def _patched_parse(sim_backend, render_backend):
    return _orig_parse(sim_backend, "sapien_cpu")

# Patch in both locations (module-level AND sapien_env's local reference)
_backend.parse_sim_and_render_backend = _patched_parse
_sapien_env.parse_sim_and_render_backend = _patched_parse

print("[cpu_render_patch] Patched SAPIEN to force sapien_cpu render backend (lavapipe)")
