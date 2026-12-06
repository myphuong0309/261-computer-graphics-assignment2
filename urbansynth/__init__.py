"""UrbanSynth - a modern-OpenGL synthetic data generator for urban street scenes.

Produces RGB images with pixel-aligned ground truth (2D boxes, instance/semantic masks,
metric depth, scene metadata, captions, tracks) for vehicle detection and
autonomous-driving perception research.
"""
import os

# pyGLFW ships an X11 and a Wayland build.  On GNOME/Wayland the Wayland build loads
# libdecor's GTK plugin, which can abort on some GSettings schemas; XWayland is the
# robust choice.  Users can override with PYGLFW_LIBRARY_VARIANT=wayland.
if os.environ.get("DISPLAY"):
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    # PyOpenGL picks EGL on Wayland sessions; an X11 GLFW window gives a GLX context.
    if os.environ["PYGLFW_LIBRARY_VARIANT"] == "x11":
        os.environ.setdefault("PYOPENGL_PLATFORM", "glx")

__version__ = "1.0.0"
