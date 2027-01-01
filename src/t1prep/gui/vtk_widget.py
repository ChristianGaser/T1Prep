"""The Qt widget VTK draws into, set up once for the windows that hold one."""

from __future__ import annotations

import vtkmodules.qt
import vtkmodules.vtkRenderingFreeType  # noqa: F401  text rendering
import vtkmodules.vtkRenderingOpenGL2   # noqa: F401  the rendering backend

# To be chosen before the widget is imported
vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402, F401
