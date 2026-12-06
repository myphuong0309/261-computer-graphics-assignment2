"""GLFW window / OpenGL 3.3 core-profile context creation."""
from __future__ import annotations

import os
import sys

import glfw
from OpenGL import GL


def create_context(width: int = 1280, height: int = 720, title: str = "UrbanSynth", visible: bool = True,
                   resizable: bool = True):
    """Create a window with an OpenGL 3.3 core context (hidden window = off-screen rendering)."""
    # A system libglfw 3.4 picks Wayland whenever WAYLAND_DISPLAY is set (EGL context), but
    # PyOpenGL is configured for GLX in urbansynth/__init__.py: ask GLFW for X11 explicitly.
    if os.environ.get("PYOPENGL_PLATFORM") == "glx" and hasattr(glfw, "PLATFORM") and os.environ.get("DISPLAY"):
        try:
            glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)
        except Exception:
            pass
    if not glfw.init():
        raise RuntimeError("glfw.init() failed - is a display available? (headless: run under xvfb-run)")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)      # required on macOS
    glfw.window_hint(glfw.VISIBLE, bool(visible))
    glfw.window_hint(glfw.RESIZABLE, bool(resizable))
    glfw.window_hint(glfw.SAMPLES, 0)                        # we do our own MSAA in an FBO
    win = glfw.create_window(width, height, title, None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("Could not create an OpenGL 3.3 core context")
    glfw.make_context_current(win)
    glfw.swap_interval(1 if visible else 0)
    return win


def gl_info() -> dict:
    return {"vendor": GL.glGetString(GL.GL_VENDOR).decode(), "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "version": GL.glGetString(GL.GL_VERSION).decode(),
            "glsl": GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION).decode()}


def destroy_context(win):
    try:
        glfw.destroy_window(win)
    finally:
        glfw.terminate()


if __name__ == "__main__":  # quick check: python -m urbansynth.gl_context
    w = create_context(visible=False)
    print(gl_info())
    destroy_context(w)
    sys.exit(0)
